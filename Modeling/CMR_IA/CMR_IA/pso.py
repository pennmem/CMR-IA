import os
import sys
import time
import json
import errno
import functools
import numpy as np
import pickle as pkl
from CMR_IA.fitting import make_boundary, obj_func


def make_noise(S, max_iter, lb, ub, path, seed=None, radius_frac=0.1):
    """
    Make the noise matrices ahead of time for the particle swarm so that all
    parallel instances perform the same operations on each parameter set.

    :param S: Particle swarm size.
    :param max_iter: Number of iterations to run.
    :param lb: Lower bounds of the parameter space.
    :param ub: Upper bounds of the parameter space.
    :param path: Directory path to write noise files into.
    :param seed: Optional seed parameter vector to cluster initial particle
        locations around (a warm start). If None, particles are initialized
        uniformly over the full [lb, ub] box.
    :param radius_frac: Half-width of the seeded init region, as a fraction of
        each parameter's (ub - lb) range. Only used when seed is provided.
    """
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    path = os.path.join(path, '')

    D = len(lb)

    # Initialize particle locations
    try:
        f = os.open(path + 'rx', flags)
        os.close(f)
        lb_mat = np.atleast_2d(lb).repeat(S, axis=0)
        ub_mat = np.atleast_2d(ub).repeat(S, axis=0)
        if seed is None:
            # Uniform over the full search box
            rx = np.random.uniform(size=(S, D))
            rx = lb_mat + rx * (ub_mat - lb_mat)
        else:
            # Warm start: jitter every particle within radius of the seed
            seed = np.asarray(seed, dtype=float)
            radius = radius_frac * (np.asarray(ub, dtype=float) - np.asarray(lb, dtype=float))
            jitter = np.random.uniform(-1, 1, size=(S, D)) * radius
            rx = np.clip(seed + jitter, lb_mat, ub_mat)
        np.savetxt(path + 'rx', rx)
    except OSError as e:
        if e.errno == errno.EEXIST:
            pass
        else:
            raise

    # Create r1 through r4 files for each iteration
    for it in range(1, max_iter + 1):
        for i in range(1, 5):
            try:
                f = os.open(path + 'r%i_iter%i' % (i, it), flags)
                os.close(f)
                r = np.random.uniform(size=(S, D))
                np.savetxt(path + 'r%i_iter%i' % (i, it), r)
            except OSError as e:
                if e.errno == errno.EEXIST:
                    pass
                else:
                    raise


def pso(func, lb, ub, df_study, df_test, sem_mat, sources, swarmsize=100,
        omega_min=.8, omega_max=.8, d_omega=.1, c1=2, c2=2, c3=0.5, c4=0.5, R=1,
        c2_min=.5, c2_max=2.5, bounds='fly', maxiter=100, algorithm='pso',
        optfile=None, outdir='outfiles/', noise_dir='noise_files/', reclaim_after=1200, neighbors=0):
    """
    Runs particle swarm optimization (PSO).

    Parameters
    ==========
    func : callable
        Objective function to minimize. Signature:
        func(param_vec, df_study, df_test, sem_mat, sources) -> (err, stats)
    lb : array
        Lower bounds of the parameter space.
    ub : array
        Upper bounds of the parameter space.
    df_study, df_test : DataFrames
        Study and test data passed through to func.
    sem_mat : array
        Semantic similarity matrix passed through to func.
    sources : array or None
        Source information passed through to func.

    Optional
    ========
    swarmsize : int
        Number of particles in the swarm (Default: 100)
    omega_min : scalar
        Minimum inertia weight (Default: 0.8)
    omega_max : scalar
        Maximum inertia weight (Default: 0.8)
    d_omega : scalar
        Delta omega for apso6 algorithm (Default: 0.1)
    c1 : scalar
        Personal acceleration constant (Default: 2.0)
    c2 : scalar
        Social acceleration constant (Default: 2.0)
    c3 : scalar
        Avoidance of personal worst constant (Default: 0.5)
    c4 : scalar
        Avoidance of global worst constant (Default: 0.5)
    R : scalar
        Max velocity as fraction of dimension range (Default: 1)
    c2_min, c2_max : scalar
        Bounds for adaptive social acceleration (Default: 0.5, 2.5)
    bounds : string
        What to do with a particle that leaves [lb, ub] (Default: 'fly'):
        'fly' leaves it outside and skips its evaluation;
        'clamp' moves it to the bound and sets its velocity in that dimension to 0;
        'bounce' moves it to the bound and sets that velocity to -0.5 * v (SPSO 2011).
    maxiter : int
        Maximum number of iterations (Default: 100)
    algorithm : string
        PSO variant: 'pso', 'pso2', 'sapso', 'dpso', 'cpso', 'apso6'
    optfile : string or None
        Path to file with a previous run's best parameters to warm-start from.
    outdir : string
        Directory for output files (Default: 'outfiles/')
    noise_dir : string
        Directory for pre-generated noise files (Default: 'noise_files/')
    neighbors : int
        Ring topology for 'pso2': each particle follows the best of itself and this many particles on each side, which
        keeps the swarm from settling early around one good particle. 0 follows the global best (Default: 0)
    reclaim_after : scalar
        Seconds an empty tempfile may sit before reclaim. Override with the CMR_RECLAIM_AFTER env var. (Default: 1200)

    Returns
    =======
    gb : array
        Best-fitting parameter set found.
    fgb : scalar
        Fitness score of the best-fitting parameter set.
    """
    assert len(lb) == len(ub), 'Lower- and upper-bounds must be the same length'
    assert hasattr(func, '__call__'), 'Invalid function handle'

    ##########
    #
    # Initialization
    #
    ##########

    lb = np.array(lb)
    ub = np.array(ub)
    outdir = os.path.join(outdir, '')
    noise_dir = os.path.join(noise_dir, '')
    unused_dim = ub == lb
    algorithm = algorithm.lower()
    assert neighbors == 0 or algorithm == 'pso2', 'The ring topology is only implemented for pso2'
    assert bounds in ('fly', 'clamp', 'bounce'), 'Unrecognized bounds rule "%s"' % bounds
    S = swarmsize  # Number of particles
    D = len(lb)  # Number of dimensions

    # Initialize global best and worst fitness values such that any new value will replace them
    fgb = np.inf
    fgw = -np.inf

    # Initialize particle best and worst fitness values such that any new value will replace them
    fpb = np.full(S, np.inf)
    fpw = np.full(S, -np.inf)

    # Initialize best and worst particle positions to NaN
    pb = np.full((S, D), np.nan)  # Best known position of each particle
    pw = np.full((S, D), np.nan)  # Worst known position of each particle

    if isinstance(optfile, str) and os.path.exists(optfile):
        old_best = np.loadtxt(optfile)
        gb = old_best[:-1]
        fgb = old_best[-1]
        print('Loaded best known parameter location from file:', gb)
        print('Best known parameter RMSD:', fgb)

    # Define maximum positive and negative velocities for each dimension
    vhigh = (ub - lb) * R
    vlow = -1 * vhigh

    # os.O_CREAT --> create file if it does not exist
    # os.O_EXCL --> error if create and file exists
    # os.O_WRONLY --> open for writing only
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY

    # Allow tuning the stale-claim reclaim threshold without editing code.
    reclaim_after = float(os.environ.get('CMR_RECLAIM_AFTER', reclaim_after))

    ##########
    #
    # PSO
    #
    ##########

    # Run PSO for maxiter iterations
    for it in range(1, maxiter + 1):
        print('Starting PSO iteration %s...' % it)

        ##########
        #
        # Update particle positions & velocities
        #
        ##########

        # If it is the first iteration, load initial particle positions and initialize velocities to zero
        if it == 1:
            print('Initializing particle locations and velocities...')
            x = np.loadtxt(noise_dir + 'rx')
            v = np.zeros((S, D))

        # If it is any iteration beyond the first, update particle positions and velocities
        else:
            print('Updating particle locations and velocities...')

            # Read in the noise files for this iteration
            r1 = np.loadtxt(noise_dir + 'r1_iter' + str(it))
            r2 = np.loadtxt(noise_dir + 'r2_iter' + str(it))
            r3 = np.loadtxt(noise_dir + 'r3_iter' + str(it))
            r4 = np.loadtxt(noise_dir + 'r4_iter' + str(it))

            # Read in the position, best/worst location, & velocity files from previous iteration.
            # If the number of values in the file does not match the number of particles, it means
            # another job is in the process of writing that file. Wait for it to finish and then
            # try again after a couple seconds.
            while True:
                try:
                    x = np.loadtxt(outdir + str(it - 1) + 'xfile.txt')
                    v = np.loadtxt(outdir + str(it - 1) + 'vfile.txt')
                    pb = np.loadtxt(outdir + str(it - 1) + 'pfile.txt')
                    pw = np.loadtxt(outdir + str(it - 1) + 'pwfile.txt')
                except ValueError:  # May throw a ValueError if it tries to read one of these files before it is fully written
                    continue
                if (len(x) == S) and (len(v) == S) and (len(pb) == S) and (len(pw) == S):
                    break
                else:
                    time.sleep(2)

            fx = np.loadtxt(outdir + 'err_iter' + str(it - 1))

            # Update particle positions based on positions, velocities, and scores from last iteration

            # Basic PSO (Shi & Eberhart, 1998)
            if algorithm == 'pso':
                # Linearly decrease inertia over iterations and update velocities
                omega = omega_max - (omega_max - omega_min) * (it - 1) / (maxiter - 1)
                t1 = c1 * r1 * (pb - x)
                for i in range(S):
                    t2 = c2 * r2[i, :] * (gb - x[i, :])
                    v[i, :] = omega * v[i, :] + t1[i, :] + t2

            # Particle swarm with constriction (Eberhart & Shi, 2000; Clerc & Kennedy, 2002)
            elif algorithm == 'pso2':
                t1 = c1 * r1 * (pb - x)
                for i in range(S):
                    lead = gb
                    if neighbors:
                        ring = np.arange(i - neighbors, i + neighbors + 1) % S
                        lead = pb[ring[np.argmin(fpb[ring])]]
                    t2 = c2 * r2[i, :] * (lead - x[i, :])
                    v[i, :] = omega_max * (v[i, :] + t1[i, :] + t2)

            # Self-Adaptive PSO (Wu & Zhou, 2007)
            elif algorithm == 'sapso':
                t1 = c1 * r1 * (pb - x)
                for i in range(S):
                    # Calculate relational distance of current particle to best location
                    rd = (fx[i] - fgb) / fx[i]
                    # Set inertia and social acceleration based on relational distance
                    omega = (omega_max - omega_min) * (1 - np.cos(.5 * np.pi * rd)) + omega_min
                    c2 = (c2_max - c2_min) * (1 - np.cos(.5 * np.pi * rd)) + c2_min
                    t2 = c2 * r2[i, :] * (gb - x[i, :])
                    v[i, :] = omega * v[i, :] + t1[i, :] + t2

            # Dispersed PSO (Cai, Cui, Zeng, & Tan, 2008)
            elif algorithm == 'dpso':
                # Linearly decrease inertia over iterations
                omega = omega_max - (omega_max - omega_min) * (it - 1) / (maxiter - 1)
                t1 = c1 * r1 * (pb - x)
                for i in range(S):
                    # Set social acceleration based on current particle's performance relative to others
                    if it == 2:
                        c2 = c2_min
                    else:
                        grade = (fx.max() - fx[i]) / (fx.max() - fx.min()) if fx.max() != fx.min() else 1
                        c2 = c2_min + (c2_max - c2_min) * grade
                    t2 = c2 * r2[i, :] * (gb - x[i, :])
                    v[i, :] = omega * v[i, :] + t1[i, :] + t2
                    # On average, mutate one dimension of one particle per iteration
                    for dim in range(D):
                        if r3[i, dim] < 1. / (S * D):
                            v[i, dim] = vlow[dim] + r4[i, dim] * (vhigh[dim] - vlow[dim])

            # Chaotic PSO (Chaunwen & Bompard, 2005)
            elif algorithm == 'cpso':
                # Shift inertia on every trial
                if it == 2:
                    omega = r3
                else:
                    omega = 4 * omega * (1 - omega)
                t1 = c1 * r1 * (pb - x)
                for i in range(S):
                    t2 = c2 * r2[i, :] * (gb - x[i, :])
                    v[i, :] = omega[i, :] * v[i, :] + t1[i, :] + t2

            # Adaptive PSO-VI (Xu, 2013)
            elif algorithm == 'apso6':
                if it == 2:
                    omega = omega_max
                # Get average absolute velocity normalized by parameter ranges (ignore flat dimensions)
                avg_v = np.mean(np.mean(np.abs(v), axis=0)[~unused_dim] / (ub - lb)[~unused_dim])
                # Calculate optimal velocity for current iteration
                opt_v = .5 * (1 + np.cos(np.pi * (it - 1) / (.95 * maxiter))) / 2
                # Adjust inertia to approach optimal velocity
                omega = max(omega - d_omega, omega_min) if avg_v >= opt_v else min(omega + d_omega, omega_max)
                t1 = c1 * r1 * (pb - x)
                for i in range(S):
                    t2 = c2 * r2[i, :] * (gb - x[i, :])
                    v[i, :] = omega * v[i, :] + t1[i, :] + t2

            else:
                raise ValueError('Unrecognized PSO algorithm "%s" -- see docstring '
                                 'for list of supported algorithms.' % algorithm)

            # Keep velocity within the bounds of [vlow, vhigh]
            for i in range(S):
                mask1 = v[i, :] < vlow
                mask2 = v[i, :] > vhigh
                v[i, mask1] = vlow[mask1]
                v[i, mask2] = vhigh[mask2]

            # Update all particles' positions
            x += v

            # Keep the particles within bounds: move to the wall, then stop ('clamp') or reverse half the velocity ('bounce')
            if bounds in ('clamp', 'bounce'):
                out = (x < lb) | (x > ub)
                x = np.clip(x, lb, ub)
                v[out] = 0 if bounds == 'clamp' else -0.5 * v[out]

        ##########
        #
        # Test model for each particle
        #
        ##########

        # If the error file for this iteration already exists, load error values from that
        if os.path.exists(outdir + 'err_iter' + str(it)):
            while True:
                fx = np.loadtxt(outdir + 'err_iter' + str(it))
                if len(fx) == S:
                    break
                else:
                    time.sleep(2)

        else:
            # Evaluate particle i and fill its (already-claimed) tempfile via the open file descriptor fd
            def run_particle(i, fd):
                oob = np.any((x[i, :] < lb) | (x[i, :] > ub))
                if not oob:
                    print('Running model for particle %s...' % i)
                    err, stats = func(x[i, :], df_study, df_test, sem_mat, sources)
                    print('Model finished with a fitness score of %s!' % err)
                else:
                    print('Skipping out-of-bounds particle %s...' % i)
                    err = np.nan
                    stats = {}

                with open(outdir + str(it) + 'data' + str(i) + '.pkl', 'wb') as f:
                    pkl.dump(stats, f, 2)

                    file_input = str(err)
                    os.write(fd, file_input.encode())
                    os.close(fd)

            # For each particle, test the model with parameters corresponding to that particle's location
            for i in range(S):
                match_file = outdir + str(it) + 'tempfile' + str(i) + '.txt'
                try:
                    # Try to claim the tempfile; if it already exists, skip to the next particle
                    fd = os.open(match_file, flags)
                    run_particle(i, fd)
                except OSError as e:
                    if e.errno == errno.EEXIST:
                        print('Model for particle %s already complete! Skipping...' % i)
                        continue
                    elif e.errno == errno.ESTALE:
                        print('Stale file handle for particle %s -- leaving it for reclaim...' % i)
                        continue
                    else:
                        raise

            # Wait until all parallel jobs have finished running the models for the current iteration
            while True:
                all_done = True
                for i in range(S):
                    path = outdir + '%stempfile%s.txt' % (it, i)
                    if os.path.exists(path) and os.path.getsize(path) > 0.0:
                        continue
                    all_done = False
                    # Reclaim if an empty tempfile has gone stale (e.g., because of a killed worker)
                    if not (os.path.exists(path) and os.path.getsize(path) == 0.0 and time.time() - os.path.getmtime(path) > reclaim_after):
                        continue
                    try:
                        os.remove(path)
                        fd = os.open(path, flags)
                    except OSError as e:
                        if e.errno in (errno.EEXIST, errno.ENOENT):
                            continue  # another survivor is already reclaiming it
                        raise
                    print('Reclaiming stale particle %s (claimant likely died)...' % i)
                    try:
                        run_particle(i, fd)
                    except OSError as e:
                        if e.errno == errno.ESTALE:
                            print('Stale file handle for particle %s -- leaving it for reclaim...' % i)
                        else:
                            raise
                if all_done:
                    break
                time.sleep(2)

            # Load the error values for this iteration from all tempfiles
            fx = np.zeros(S)
            for i in range(S):
                fx[i] = np.loadtxt(outdir + '%stempfile%s.txt' % (it, i))

        ##########
        #
        # Search for new best/worst scores
        #
        ##########

        # Check whether any new best and worst positions have been found
        print('Checking for new best/worst particle positions...')
        for i in range(S):

            # Skip particles that were out of bounds, and therefore were not scored
            if np.isnan(fx[i]):
                continue

            # Check whether the particle's current position is better than its previous best location
            if fx[i] < fpb[i]:
                print('New best location for particle %s!' % i)
                pb[i, :] = x[i, :].copy()
                fpb[i] = fx[i]

                # Check whether the particle's current position is better than the previous global best
                if fx[i] < fgb:
                    print('Particle %s found a new best global location!' % i)
                    gb = x[i, :].copy()
                    fgb = fx[i]

            # Check whether the particle's current position is worse than its previous worst location
            if fx[i] > fpw[i]:
                print('New worst location for particle %s!' % i)
                pw[i, :] = x[i, :].copy()
                fpw[i] = fx[i]

                # Check whether the particle's current position is worse than the previous global worst
                if fx[i] > fgw:
                    print('Particle %s found a new worst global location!' % i)
                    fgw = fx[i]

        ##########
        #
        # Save results of iteration
        #
        ##########

        # Save the results from the current iteration before moving on to the next
        param_files = [outdir + str(it) + 'xfile.txt', outdir + str(it) + 'pfile.txt',
                       outdir + str(it) + 'pwfile.txt', outdir + str(it) + 'vfile.txt',
                       outdir + 'err_iter' + str(it)]
        param_entries = [x, pb, pw, v, fx]
        for i in range(len(param_entries)):
            try:
                f = os.open(param_files[i], flags)
                os.close(f)
                np.savetxt(param_files[i], param_entries[i])
                print('Saved iteration results to %s!' % param_files[i])
            except OSError as e:
                if e.errno == errno.EEXIST:
                    continue
                else:
                    raise
        print('Iteration %s complete!' % it)

    return gb, fgb


def run_pso(simu_name, df_study, df_test, sem_mat, swarm_size=200, n_iter=200, sources=None, outdir="outfiles/", noise_dir="noise_files/", seed_file=None, seed_radius_frac=0.1, noise_only=False, fixed=None, neighbors=0):
    """
    Set up and run PSO for a given simulation.

    :param simu_name: Simulation name key (e.g. "S2", "1", "6b").
    :param df_study: Study DataFrame (or None for continuous-recognition sims).
    :param df_test: Test DataFrame.
    :param sem_mat: Semantic similarity matrix.
    :param sources: Source information.
    :param outdir: Directory for PSO output files.
    :param noise_dir: Directory for pre-generated noise files.
    :param seed_file: Optional path to a JSON of parameter values to warm-start
        from. Must contain every parameter being fitted for this simulation.
    :param seed_radius_frac: Half-width of the seeded init region, as a fraction
        of each parameter's range. Only used when seed_file is provided.
    :param noise_only: If True, only write the noise files and return without fitting.
    :param fixed: Optional dict of settings of this fit that are not fitted, over fixed_params(simu_name).
    :param neighbors: Ring neighbors on each side of a particle (see pso); 0 is the global best.
    """
    outdir = os.path.join(outdir, '')
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(noise_dir, exist_ok=True)

    # Set PSO parameters
    alg = 'pso2'
    swarmsize = swarm_size
    n_iter = n_iter
    omega_min = .72984 if alg in ('pso2', 'awl') else .3 if alg == 'apso6' else .4
    omega_max = .72984 if alg in ('pso2', 'awl') else .9
    d_omega = .1
    c1 = 2.05 if alg == 'pso2' else 1.845 if alg == 'awl' else 1.496172
    c2 = 2.05 if alg == 'pso2' else 1.845 if alg == 'awl' else 1.496172
    c3 = .205
    c4 = .205
    c2_min = .5
    c2_max = 2.5
    R = 1
    bounds = 'bounce'

    # Set parameter boundaries and bind simu_name into the objective function
    lb, ub, what_to_fit = make_boundary(simu_name)
    func = functools.partial(obj_func, simu_name=simu_name, fixed=fixed)

    # Build a seed vector for a warm start, if a seed file was provided
    seed = None
    if seed_file is not None:
        with open(seed_file) as f:
            seed_dict = json.load(f)
        missing = [p for p in what_to_fit if p not in seed_dict]
        if missing:
            raise ValueError("Seed file %s is missing fitted parameters: %s" % (seed_file, missing))
        seed = [seed_dict[p] for p in what_to_fit]
        print('Seeding initial particles around:', dict(zip(what_to_fit, seed)))

    print('Generating noise files...')
    make_noise(swarmsize, n_iter, lb, ub, noise_dir, seed=seed, radius_frac=seed_radius_frac)
    if noise_only:
        return

    print('Initiating particle swarm optimization...')
    start_time = time.time()
    xopt, fopt = pso(func, lb, ub, df_study, df_test, sem_mat, sources,
                     swarmsize=swarmsize, maxiter=n_iter,
                     omega_min=omega_min, omega_max=omega_max, d_omega=d_omega,
                     c1=c1, c2=c2, c3=c3, c4=c4, R=R,
                     c2_min=c2_min, c2_max=c2_max, algorithm=alg,
                     optfile=None, bounds=bounds,
                     outdir=outdir, noise_dir=noise_dir, neighbors=neighbors)

    print(fopt, xopt)
    print("Run time: " + str(time.time() - start_time))
    sys.stdout.flush()

    np.savetxt(outdir + 'xoptb.txt', xopt, delimiter=',', fmt='%f')
