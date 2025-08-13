use super::*;
use nalgebra::DVector;
use num_traits::Float;
use std::fmt;

/// Conjugate Gradient solver for symmetric positive definite matrices
pub struct ConjugateGradient<M> {
    _phantom: std::marker::PhantomData<M>,
}

impl<M> ConjugateGradient<M> {
    pub fn new() -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

/// CG solver error
#[derive(Debug, Clone)]
pub enum CgError {
    NotConverged,
    InvalidMatrix,
    InvalidDimensions,
}

impl fmt::Display for CgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CgError::NotConverged => write!(f, "CG algorithm did not converge"),
            CgError::InvalidMatrix => write!(f, "Matrix is not suitable for CG"),
            CgError::InvalidDimensions => write!(f, "Matrix and vector dimensions do not match"),
        }
    }
}

impl std::error::Error for CgError {}
impl<T, M> IterativeAlgorithm<T> for ConjugateGradient<M>
where
    T: Float + nalgebra::ComplexField<RealField = T> + Copy + Send + Sync + 'static + fmt::LowerExp,
    M: SparseMatrixData<Scalar = T>,
{
    type Matrix = M;
    type Error = CgError;

    fn solve(
        &self,
        matrix: &Self::Matrix,
        rhs: &DVector<T>,
        initial_guess: Option<&DVector<T>>,
        params: &AlgorithmParameters,
    ) -> Result<AlgorithmResult<DVector<T>>, Self::Error> {
        let start_time = std::time::Instant::now();
        let (rows, cols) = matrix.shape();

        if rows != cols {
            return Err(CgError::InvalidMatrix);
        }

        if rows != rhs.len() {
            return Err(CgError::InvalidDimensions);
        }

        let mut x = initial_guess
            .cloned()
            .unwrap_or_else(|| DVector::zeros(rows));
        let mut r = rhs - &matrix.matvec(&x);
        let mut p = r.clone();
        let mut rsold = r.dot(&r);

        let tolerance = T::from(params.tolerance).unwrap();
        let mut converged = false;
        let mut iterations = 0;

        for iter in 0..params.max_iterations {
            iterations = iter;

            let ap = matrix.matvec(&p);
            let alpha = rsold / p.dot(&ap);

            x.axpy(alpha, &p, T::one());
            r.axpy(-alpha, &ap, T::one());

            let rsnew = r.dot(&r);
            let residual = Float::sqrt(rsnew);

            if residual < tolerance {
                converged = true;
                break;
            }

            let beta = rsnew / rsold;
            p = &r + p.scale(beta);
            rsold = rsnew;

            if params.verbose && iter % 10 == 0 {
                println!("CG iteration {}: residual = {:.6e}", iter, residual);
            }
        }

        let execution_time = start_time.elapsed();

        Ok(AlgorithmResult {
            solution: x,
            iterations,
            residual: Float::sqrt(rsold).to_f64().unwrap_or(f64::INFINITY),
            converged,
            execution_time,
        })
    }

    fn name(&self) -> &'static str {
        "Conjugate Gradient"
    }
}

/// BiCGSTAB solver for non-symmetric matrices
pub struct BiCGSTAB<M> {
    _phantom: std::marker::PhantomData<M>,
}

impl<M> BiCGSTAB<M> {
    pub fn new() -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

/// BiCGSTAB solver error
#[derive(Debug, Clone)]
pub enum BiCgStabError {
    NotConverged,
    InvalidMatrix,
    InvalidDimensions,
    NumericalBreakdown,
}

impl fmt::Display for BiCgStabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BiCgStabError::NotConverged => write!(f, "BiCGSTAB algorithm did not converge"),
            BiCgStabError::InvalidMatrix => write!(f, "Matrix is not suitable for BiCGSTAB"),
            BiCgStabError::InvalidDimensions => {
                write!(f, "Matrix and vector dimensions do not match")
            }
            BiCgStabError::NumericalBreakdown => write!(f, "BiCGSTAB numerical breakdown"),
        }
    }
}

impl std::error::Error for BiCgStabError {}

impl<T, M> IterativeAlgorithm<T> for BiCGSTAB<M>
where
    T: Float + nalgebra::ComplexField<RealField = T> + Copy + Send + Sync + 'static + fmt::LowerExp,
    M: SparseMatrixData<Scalar = T>,
{
    type Matrix = M;
    type Error = BiCgStabError;

    fn solve(
        &self,
        matrix: &Self::Matrix,
        rhs: &DVector<T>,
        initial_guess: Option<&DVector<T>>,
        params: &AlgorithmParameters,
    ) -> Result<AlgorithmResult<DVector<T>>, Self::Error> {
        let start_time = std::time::Instant::now();
        let (rows, cols) = matrix.shape();

        if rows != cols {
            return Err(BiCgStabError::InvalidMatrix);
        }

        if rows != rhs.len() {
            return Err(BiCgStabError::InvalidDimensions);
        }

        let mut x = initial_guess
            .cloned()
            .unwrap_or_else(|| DVector::zeros(rows));
        let mut r = rhs - &matrix.matvec(&x);
        let r_star = r.clone();

        let mut p = DVector::zeros(rows);
        let mut v = DVector::zeros(rows);
        let mut rho_old = T::one();
        let mut alpha = T::one();
        let mut omega = T::one();

        let tolerance = T::from(params.tolerance).unwrap();
        let mut converged = false;
        let mut iterations = 0;

        for iter in 0..params.max_iterations {
            iterations = iter;

            let rho = r_star.dot(&r);
            if Float::abs(rho) < T::from(1e-14).unwrap() {
                return Err(BiCgStabError::NumericalBreakdown);
            }

            if iter == 0 {
                p = r.clone();
            } else {
                let beta = (rho / rho_old) * (alpha / omega);
                p = &r + (&p - v.scale(omega)).scale(beta);
            }

            v = matrix.matvec(&p);
            alpha = rho / r_star.dot(&v);

            let s = &r - v.scale(alpha);
            let residual = s.norm();

            if residual < tolerance {
                x.axpy(alpha, &p, T::one());
                converged = true;
                break;
            }

            let t = matrix.matvec(&s);
            omega = t.dot(&s) / t.dot(&t);

            x.axpy(alpha, &p, T::one());
            x.axpy(omega, &s, T::one());
            r = &s - t.scale(omega);

            let final_residual = r.norm();
            if final_residual < tolerance {
                converged = true;
                break;
            }
            rho_old = rho;

            if params.verbose && iter % 10 == 0 {
                println!(
                    "BiCGSTAB iteration {}: residual = {:.6e}",
                    iter, final_residual
                );
            }
        }

        let execution_time = start_time.elapsed();

        Ok(AlgorithmResult {
            solution: x,
            iterations,
            residual: r.norm().to_f64().unwrap_or(f64::INFINITY),
            converged,
            execution_time,
        })
    }

    fn name(&self) -> &'static str {
        "BiCGSTAB"
    }
}
