"""Test HDF5 outputs."""
# TODO: add sphere outputs and more curviliner interpolations

import pytest
import numpy as np
import dedalus.public as d3
from dedalus.tools.cache import CachedFunction
import h5py
import tempfile
import pathlib


# Check if parallel h5py is available
parallel_range = ['gather', 'virtual']
if h5py.get_config().mpi:
    parallel_range.append('mpio')
else:
    parallel_range.append(pytest.param('mpio', marks=pytest.mark.xfail(reason="parallel h5py not available")))


dealias_range = [3/2]
dtype_range = [np.float64, np.complex128]
layout_range = ['g', 'c']
scales_range = [1, 3/2, pytest.param(1/2, marks=pytest.mark.xfail(reason="evaluator not copying correctly for scales < 1"))]


@CachedFunction
def build_disk(Nphi, Nr, k, dealias, dtype, radius=1):
    c = d3.PolarCoordinates('phi', 'r')
    d = d3.Distributor(c, dtype=dtype)
    b = d3.DiskBasis(c, (Nphi, Nr), radius=radius, k=k, dealias=dealias, dtype=dtype)
    phi, r = d.local_grids(b)
    x, y = c.cartesian(phi, r)
    return c, d, b, phi, r, x, y


@CachedFunction
def build_annulus(Nphi, Nr, k, dealias, dtype, radii=(0.5, 1)):
    c = d3.PolarCoordinates('phi', 'r')
    d = d3.Distributor(c, dtype=dtype)
    b = d3.AnnulusBasis(c, (Nphi, Nr), radii=radii, k=k, dealias=dealias, dtype=dtype)
    phi, r = d.local_grids(b)
    x, y = c.cartesian(phi, r)
    return c, d, b, phi, r, x, y


@CachedFunction
def build_ball(Nphi, Ntheta, Nr, k, dealias, dtype, radius=1):
    c = d3.SphericalCoordinates('phi', 'theta', 'r')
    d = d3.Distributor(c, dtype=dtype)
    b = d3.BallBasis(c, (Nphi, Ntheta, Nr), radius=radius, k=k, dealias=dealias, dtype=dtype)
    phi, theta, r = d.local_grids(b)
    x, y, z = c.cartesian(phi, theta, r)
    return c, d, b, phi, theta, r, x, y, z


@CachedFunction
def build_shell(Nphi, Ntheta, Nr, k, dealias, dtype, radii=(0.5, 1)):
    c = d3.SphericalCoordinates('phi', 'theta', 'r')
    d = d3.Distributor(c, dtype=dtype)
    b = d3.ShellBasis(c, (Nphi, Ntheta, Nr), radii=radii, k=k, dealias=dealias, dtype=dtype)
    phi, theta, r = d.local_grids(b)
    x, y, z = c.cartesian(phi, theta, r)
    return c, d, b, phi, theta, r, x, y, z


@pytest.mark.parametrize('N', [8])
@pytest.mark.parametrize('dealias', dealias_range)
@pytest.mark.parametrize('dtype', dtype_range)
@pytest.mark.parametrize('output_scales', scales_range)
@pytest.mark.parametrize('output_layout', layout_range)
@pytest.mark.parametrize('parallel', parallel_range)
def test_cartesian_output(N, dealias, dtype, output_scales, output_layout, parallel):
    """Test outputs of 0d/1d/2d/3d tasks in 3d FFC problem."""
    # Bases
    c = d3.CartesianCoordinates('x', 'y', 'z')
    d = d3.Distributor(c, dtype=dtype)
    xb = d3.Fourier(c.coords[0], size=N, bounds=(0, 1), dealias=dealias, dtype=dtype)
    yb = d3.Fourier(c.coords[1], size=N, bounds=(0, 1), dealias=dealias, dtype=dtype)
    zb = d3.Chebyshev(c.coords[2], size=N, bounds=(0, 1), dealias=dealias)
    x, y, z = d.local_grids(xb, yb, zb)
    # Fields
    u = d.Field(name='u', bases=(xb,yb,zb))
    u['g'] = np.sin(x) * np.sin(y) * np.sin(z)
    # Problem
    problem = d3.IVP([u])
    problem.add_equation("dt(u) = 0")
    solver = problem.build_solver("RK111")
    # Output
    tasks = [u, u(x=0), u(y=0), u(z=0), u(x=0,y=0), u(x=0,z=0), u(y=0,z=0), u(x=0,y=0,z=0)]
    with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
        output = solver.evaluator.add_file_handler(tempdir, iter=1, parallel=parallel)
        for task in tasks:
            output.add_task(task, layout=output_layout, name=str(task), scales=output_scales)
        solver.evaluate_handlers([output])
        # Check solution
        with h5py.File(f'{tempdir}/{pathlib.Path(tempdir).stem}_s1.h5', mode='r') as file:
            for task in tasks:
                task_saved = file['tasks'][str(task)][-1]
                task = task.evaluate()
                task.change_scales(output_scales)
                assert np.allclose(task[output_layout], task_saved)


def check_grid_scales(dist, bases, output_scales):
    """Check that saved grids match the data shape and the bases' grids for the output scales."""
    u = dist.Field(name='u', bases=bases)
    problem = d3.IVP([u])
    problem.add_equation("dt(u) = 0")
    solver = problem.build_solver("RK111")
    with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
        output = solver.evaluator.add_file_handler(tempdir, iter=1)
        output.add_task(u, layout='g', name='u', scales=output_scales)
        solver.evaluate_handlers([output])
        # Check grids, skipping leading write axis
        grids = dist.local_grids(*bases, scales=output_scales)
        with h5py.File(f'{tempdir}/{pathlib.Path(tempdir).stem}_s1.h5', mode='r') as file:
            dset = file['tasks']['u']
            for axis, grid in enumerate(grids):
                assert dset.shape[1+axis] == grid.size
                saved_grid = dset.dims[1+axis][0][:]
                assert saved_grid.shape == (grid.size,)
                assert np.allclose(saved_grid, grid.ravel())


@pytest.mark.parametrize('dtype', dtype_range)
@pytest.mark.parametrize('output_scales', [(1/4, 1/2, 1), (1, 3/2, 1/2)])
def test_cartesian_output_anisotropic_scales(dtype, output_scales):
    """Test output grids for different scales along each axis in 3d FFC problem."""
    c = d3.CartesianCoordinates('x', 'y', 'z')
    d = d3.Distributor(c, dtype=dtype)
    xb = d3.Fourier(c['x'], size=16, bounds=(0, 1), dealias=3/2, dtype=dtype)
    yb = d3.Fourier(c['y'], size=16, bounds=(0, 2), dealias=3/2, dtype=dtype)
    zb = d3.Chebyshev(c['z'], size=16, bounds=(0, 3), dealias=3/2)
    check_grid_scales(d, (xb, yb, zb), output_scales)


@pytest.mark.parametrize('dtype', dtype_range)
@pytest.mark.parametrize('output_scales', [(1/4, 1/2, 1), (1, 3/2, 1/2)])
def test_cylinder_output_anisotropic_scales(dtype, output_scales):
    """Test output grids for different scales along each axis in periodic cylinder."""
    cz = d3.Coordinate('z')
    cp = d3.PolarCoordinates('phi', 'r')
    c = d3.DirectProduct(cz, cp)
    d = d3.Distributor(c, dtype=dtype)
    zb = d3.Fourier(cz, size=16, bounds=(0, 1), dealias=3/2, dtype=dtype)
    db = d3.DiskBasis(cp, (16, 8), radius=1, dealias=3/2, dtype=dtype)
    check_grid_scales(d, (zb, db), output_scales)


@pytest.mark.parametrize('basis', [build_disk, build_annulus])
@pytest.mark.parametrize('Nphi', [12])
@pytest.mark.parametrize('Nr', [6])
@pytest.mark.parametrize('k', [1])
@pytest.mark.parametrize('dealias', dealias_range)
@pytest.mark.parametrize('dtype', dtype_range)
@pytest.mark.parametrize('output_scales', scales_range)
@pytest.mark.parametrize('output_layout', ['g'])
@pytest.mark.parametrize('parallel', parallel_range)
def test_polar_output(basis, Nphi, Nr, k, dealias, dtype, output_scales, output_layout, parallel):
    """Test outputs of various tasks in polar problem."""
    # Basis
    c, d, b, phi, r, x, y = basis(Nphi, Nr, k, dealias, dtype)
    # Fields
    u = d.Field(name='u', bases=b)
    u['g'] = np.sin(x) * np.sin(y)
    # Problem
    problem = d3.IVP([u])
    problem.add_equation("dt(u) = 0")
    solver = problem.build_solver("RK111", matrix_coupling=[False, True])
    # Output
    tasks = [u, u(phi=np.pi), u(r=1.0)]
    with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
        output = solver.evaluator.add_file_handler(tempdir, iter=1, parallel=parallel)
        for task in tasks:
            output.add_task(task, layout=output_layout, name=str(task), scales=output_scales)
        solver.evaluate_handlers([output])
        # Check solution
        with h5py.File(f'{tempdir}/{pathlib.Path(tempdir).stem}_s1.h5', mode='r') as file:
            for task in tasks:
                task_saved = file['tasks'][str(task)][-1]
                task = task.evaluate()
                if not isinstance(task, d3.LockedField):
                    task.change_scales(output_scales)
                assert np.allclose(task[output_layout], task_saved)


@pytest.mark.parametrize('basis', [build_ball, build_shell])
@pytest.mark.parametrize('Nphi', [12])
@pytest.mark.parametrize('Ntheta', [6])
@pytest.mark.parametrize('Nr', [6])
@pytest.mark.parametrize('k', [1])
@pytest.mark.parametrize('dealias', dealias_range)
@pytest.mark.parametrize('dtype', dtype_range)
@pytest.mark.parametrize('output_scales', scales_range)
@pytest.mark.parametrize('output_layout', ['g'])
@pytest.mark.parametrize('parallel', parallel_range)
def test_spherical_output(basis, Nphi, Ntheta, Nr, k, dealias, dtype, output_scales, output_layout, parallel):
    """Test outputs of various tasks in 3d spherical problem."""
    # Basis
    c, d, b, phi, theta, r, x, y, z = basis(Nphi, Ntheta, Nr, k, dealias, dtype)
    # Fields
    u = d.Field(name='u',bases=(b,))
    u['g'] = np.sin(x) * np.sin(y) * np.sin(z)
    # Problem
    problem = d3.IVP([u])
    problem.add_equation("dt(u) = 0")
    solver = problem.build_solver("RK111", matrix_coupling=[False, False, True])
    # Output
    tasks = [u, u(phi=np.pi), u(theta=np.pi/2), u(r=1.0)]
    with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
        output = solver.evaluator.add_file_handler(tempdir, iter=1, parallel=parallel)
        for task in tasks:
            output.add_task(task, layout=output_layout, name=str(task), scales=output_scales)
        solver.evaluate_handlers([output])
        # Check solution
        with h5py.File(f'{tempdir}/{pathlib.Path(tempdir).stem}_s1.h5', mode='r') as file:
            for task in tasks:
                task_saved = file['tasks'][str(task)][-1]
                task = task.evaluate()
                if not isinstance(task, d3.LockedField):
                    task.change_scales(output_scales)
                assert np.allclose(task[output_layout], task_saved)

