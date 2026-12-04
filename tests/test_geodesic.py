import numpy as np
from scipy.integrate import cumulative_trapezoid
from mbam import Geodesic
from mbam.finite_difference import jacobian_func, Avv_func

import model_linear as mlin
import model_exp as mexp


# Derivative functions for the linear model
J_fn = jacobian_func(mlin.f, mlin.M, mlin.N)
Avv_fn = Avv_func(mlin.f)

# Calculate the geodesic
# Linear model
geo_lin = Geodesic(mlin.f, J_fn, Avv_fn, mlin.xi, mlin.vi)
geo_lin.integrate(1000.0)
len_ts = len(geo_lin.ts)

# Exponential model with parameterspacenorm=True
geo_exp1 = Geodesic(
    mexp.f, mexp.jac_an, mexp.Avv_an, mexp.xi, mexp.vi, parameterspacenorm=True
)
geo_exp1.integrate(1000.0)
# Exponential model with parameterspacenorm=False
geo_exp2 = Geodesic(
    mexp.f, mexp.jac_an, mexp.Avv_an, mexp.xi, mexp.vi, parameterspacenorm=False
)
geo_exp2.integrate(1000.0)


def test_attributes():
    assert hasattr(geo_lin, "xs")
    assert hasattr(geo_lin, "rs")
    assert hasattr(geo_lin, "vs")
    assert hasattr(geo_lin, "ts")
    assert hasattr(geo_lin, "taus")


def test_derivative_shape():
    assert J_fn(mlin.xi).shape == (mlin.M, mlin.N)
    assert Avv_fn(mlin.xi, mlin.vi).shape == (mlin.M,)


def test_derivative_value():
    assert np.allclose(J_fn(mlin.xi), mlin.J)
    assert np.allclose(Avv_fn(mlin.xi, mlin.vi), 0.0)


def test_vs():
    """For a linear model, the velocitY in parameter space should be constant,
    and it should be the same as the initial velocity.
    """
    assert geo_lin.vs.shape == (len_ts, mlin.N)
    for vs in geo_lin.vs:
        assert np.allclose(vs, mlin.vi)


def test_xs():
    """Since vs is constant, then in each integration step, dx = vi * dt."""
    assert geo_lin.xs.shape == (len_ts, mlin.N)
    for ii in range(len_ts - 1):
        dx = mlin.vi * (geo_lin.ts[ii + 1] - geo_lin.ts[ii])
        assert np.allclose(dx, (geo_lin.xs[ii + 1] - geo_lin.xs[ii]))


def test_rs():
    """To test geo.rs values, we only need to check if geo.rs == J @ geo.xs."""
    assert geo_lin.rs.shape == (len_ts, mlin.M)
    for xs, rs in zip(geo_lin.xs, geo_lin.rs):
        assert np.allclose(rs, mlin.J @ xs)


def test_taus():
    """The product J.v gives dtau/dt. So, we can integrate this quantity and
    compare it to geo.taus.
    """
    assert geo_lin.taus.shape == (len_ts,)
    dtaus = [
        np.linalg.norm(J_fn(xs) @ vs) for xs, vs in zip(geo_lin.xs, geo_lin.vs)
    ]
    taus = np.append(0.0, cumulative_trapezoid(dtaus, geo_lin.ts))
    assert np.allclose(geo_lin.taus, taus)


def test_parameterspacenorm():
    """Test if the the implementation to use constant parameter space norm is
    implemented correctly. This is done by checking the geodesic velocity in
    parameter space. If parameterspacenorm=True, then the geodesic velocity
    should be constant.
    """
    # parameterspacenorm=True
    # To check if the velocity is constant we can compare the speed (the norm
    # of velocity) in each step to the mean speed value over the entire steps.
    # If the velocity is constant, the speed in each step should be close
    # enough to the mean speed, where the deviation is probably from some
    # numerical error.
    geo_exp1_speed = np.linalg.norm(geo_exp1.vs, axis=1)
    geo_exp1_speed_mean = np.mean(geo_exp1_speed)
    assert np.allclose(
        geo_exp1_speed, geo_exp1_speed_mean, atol=1e-4, rtol=1e-4
    )

    # parameterspacenorm=False
    # On the other side, if parameterspacenorm=False, then the velocity in
    # parameter space is not constant. The deviation of the speed from the mean
    # speed should be large.
    geo_exp2_speed = np.linalg.norm(geo_exp2.vs, axis=1)
    geo_exp2_speed_mean = np.mean(geo_exp2_speed)
    assert not np.allclose(geo_exp2_speed, geo_exp2_speed_mean)


def test_invSVD_acceleration():
    """Test that invSVD=True computes -V S^{-1} U^T Avv (dividing by singular
    values before rotating back into parameter coordinates) and matches the
    normal-equations and least-squares solutions.
    """
    J = np.array([[1.0, 2.0], [3.0, 7.0], [2.0, 4.0]])
    Avv_vec = np.array([1.0, 3.0, 5.0])
    x0 = np.array([0.0, 0.0])
    v0 = np.array([1.0, 0.0])
    xvtau = np.concatenate((x0, v0, [0.0]))

    geo_svd = Geodesic(
        lambda x: J @ x,
        lambda x: J,
        lambda x, v: Avv_vec,
        x0,
        v0,
        parameterspacenorm=False,
        invSVD=True,
    )
    geo_solve = Geodesic(
        lambda x: J @ x,
        lambda x: J,
        lambda x, v: Avv_vec,
        x0,
        v0,
        parameterspacenorm=False,
        invSVD=False,
    )

    a_svd = geo_svd.geodesic_rhs(0.0, xvtau)[2:4]
    a_solve = geo_solve.geodesic_rhs(0.0, xvtau)[2:4]
    a_lstsq = -np.linalg.lstsq(J, Avv_vec, rcond=None)[0]

    assert np.allclose(a_svd, [-9.4, 3.6])
    assert np.allclose(a_svd, a_solve)
    assert np.allclose(a_svd, a_lstsq)


def test_invSVD_regularization():
    """Test that invSVD=True respects lam and dtd regularization consistently
    with the normal-equations (invSVD=False) branch.
    """
    J = np.array([[1.0, 2.0], [3.0, 7.0], [2.0, 4.0]])
    Avv_vec = np.array([1.0, 3.0, 5.0])
    x0 = np.array([0.0, 0.0])
    v0 = np.array([1.0, 0.0])
    xvtau = np.concatenate((x0, v0, [0.0]))

    # Default dtd (identity) with non-zero lam
    geo_svd_eye = Geodesic(
        lambda x: J @ x,
        lambda x: J,
        lambda x, v: Avv_vec,
        x0,
        v0,
        lam=0.5,
        parameterspacenorm=False,
        invSVD=True,
    )
    geo_solve_eye = Geodesic(
        lambda x: J @ x,
        lambda x: J,
        lambda x, v: Avv_vec,
        x0,
        v0,
        lam=0.5,
        parameterspacenorm=False,
        invSVD=False,
    )
    a_svd_eye = geo_svd_eye.geodesic_rhs(0.0, xvtau)[2:4]
    a_solve_eye = geo_solve_eye.geodesic_rhs(0.0, xvtau)[2:4]
    assert np.allclose(a_svd_eye, a_solve_eye)

    # Custom symmetric positive-definite dtd with non-zero lam
    dtd = np.array([[2.0, 0.5], [0.5, 3.0]])
    geo_svd_dtd = Geodesic(
        lambda x: J @ x,
        lambda x: J,
        lambda x, v: Avv_vec,
        x0,
        v0,
        lam=0.5,
        dtd=dtd,
        parameterspacenorm=False,
        invSVD=True,
    )
    geo_solve_dtd = Geodesic(
        lambda x: J @ x,
        lambda x: J,
        lambda x, v: Avv_vec,
        x0,
        v0,
        lam=0.5,
        dtd=dtd,
        parameterspacenorm=False,
        invSVD=False,
    )
    a_svd_dtd = geo_svd_dtd.geodesic_rhs(0.0, xvtau)[2:4]
    a_solve_dtd = geo_solve_dtd.geodesic_rhs(0.0, xvtau)[2:4]
    assert np.allclose(a_svd_dtd, a_solve_dtd)


def test_invSVD_geodesic_trajectory():
    """Test that integrating the exponential model geodesic with invSVD=True
    matches invSVD=False.
    """
    geo_solve = Geodesic(
        mexp.f,
        mexp.jac_an,
        mexp.Avv_an,
        mexp.xi,
        mexp.vi,
        parameterspacenorm=True,
        invSVD=False,
    )
    geo_svd = Geodesic(
        mexp.f,
        mexp.jac_an,
        mexp.Avv_an,
        mexp.xi,
        mexp.vi,
        parameterspacenorm=True,
        invSVD=True,
    )
    geo_solve.integrate(1.0)
    geo_svd.integrate(1.0)
    assert np.allclose(geo_svd.xs[-1], geo_solve.xs[-1], atol=1e-6, rtol=1e-6)
    assert np.allclose(geo_svd.vs[-1], geo_solve.vs[-1], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    test_attributes()
    test_derivative_shape()
    test_derivative_value()
    test_vs()
    test_xs()
    test_rs()
    test_taus()
    test_parameterspacenorm()
    test_invSVD_acceleration()
    test_invSVD_regularization()
    test_invSVD_geodesic_trajectory()
