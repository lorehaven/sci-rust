//! `scipy.stats.random_table`: random two-way tables with fixed row and column sums.

use num_rs::random::{Generator, PCG64};

use crate::special::gammaln;
use crate::{ErrorKind, NumError, Result};

/// How [`RandomTable::rvs`] draws a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableMethod {
    /// Boyett's algorithm: shuffle the column labels of all `n` items and cut them into rows.
    Boyett,
    /// Patefield's algorithm AS 159, one conditional draw per cell.
    Patefield,
}

/// The distribution of random tables with fixed margins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RandomTable {
    row: Vec<i64>,
    col: Vec<i64>,
    total: i64,
}

fn value_error(message: &str) -> NumError {
    NumError::new(ErrorKind::Value, message.to_string())
}

impl RandomTable {
    /// The tables with the row sums `row` and column sums `col`.
    ///
    /// # Errors
    /// `ValueError` for a negative entry, empty margins, or different totals.
    pub fn new(row: &[i64], col: &[i64]) -> Result<Self> {
        if row.is_empty() || col.is_empty() {
            return Err(value_error("`row` and `col` must not be empty"));
        }
        if row.iter().chain(col).any(|&v| v < 0) {
            return Err(value_error(
                "each element of `row` and `col` must be non-negative",
            ));
        }
        let (n, m) = (row.iter().sum::<i64>(), col.iter().sum::<i64>());
        if n != m {
            return Err(value_error("sums over `row` and `col` must be equal"));
        }
        Ok(Self {
            row: row.to_vec(),
            col: col.to_vec(),
            total: n,
        })
    }

    /// The method SciPy picks: Patefield's for `n > ln(n + 1) * cells`, Boyett's otherwise.
    #[must_use]
    pub fn default_method(&self) -> TableMethod {
        let cells = (self.row.len() * self.col.len()) as f64;
        if self.total as f64 > ((self.total + 1) as f64).ln() * cells {
            TableMethod::Patefield
        } else {
            TableMethod::Boyett
        }
    }

    /// `size` tables drawn from `rng` exactly as SciPy does for the same generator.
    pub fn rvs(
        &self,
        size: usize,
        method: Option<TableMethod>,
        rng: &mut Generator<PCG64>,
    ) -> Vec<Vec<Vec<i64>>> {
        let method = method.unwrap_or_else(|| self.default_method());
        let (nr, nc) = (self.row.len(), self.col.len());
        let mut out = Vec::with_capacity(size);
        match method {
            TableMethod::Boyett => {
                let mut items: Vec<usize> = Vec::with_capacity(self.total as usize);
                for (j, &c) in self.col.iter().enumerate() {
                    items.extend(std::iter::repeat_n(j, c as usize));
                }
                for _ in 0..size {
                    // the label array is shuffled in place, draw after draw
                    rng.shuffle(&mut items);
                    let mut table = vec![vec![0_i64; nc]; nr];
                    let mut pos = 0;
                    for (i, &r) in self.row.iter().enumerate() {
                        for &j in &items[pos..pos + r as usize] {
                            table[i][j] += 1;
                        }
                        pos += r as usize;
                    }
                    out.push(table);
                }
            }
            TableMethod::Patefield => {
                let mut fact = vec![0.0; self.total as usize + 1];
                for i in 2..fact.len() {
                    fact[i] = fact[i - 1] + (i as f64).ln();
                }
                for _ in 0..size {
                    out.push(self.patefield(&fact, rng));
                }
            }
        }
        out
    }

    #[allow(clippy::many_single_char_names, clippy::needless_range_loop)]
    fn patefield(&self, fact: &[f64], rng: &mut Generator<PCG64>) -> Vec<Vec<i64>> {
        let (nr, nc) = (self.row.len(), self.col.len());
        let mut table = vec![vec![0_i64; nc]; nr];
        let mut jwork: Vec<i64> = self.col[..nc - 1].to_vec();
        let mut jc = self.total;
        let f = |v: i64| fact[v as usize];
        for l in 0..nr - 1 {
            let mut ia = self.row[l];
            let mut ic = jc;
            jc -= ia;
            for m in 0..nc - 1 {
                let id = jwork[m];
                let ie = ic;
                ic -= id;
                let ib = ie - ia;
                let ii = ib - id;
                if ie == 0 {
                    ia = 0;
                    break;
                }
                let mut u = rng.random(&[1]).to_vec()[0];
                let nlm_final = loop {
                    let mut nlm = (ia as f64 * (id as f64 / ie as f64) + 0.5) as i64;
                    let mut x = (f(ia) + f(ib) + f(ic) + f(id)
                        - f(ie)
                        - f(nlm)
                        - f(id - nlm)
                        - f(ia - nlm)
                        - f(ii + nlm))
                    .exp();
                    if x >= u {
                        break nlm;
                    }
                    let mut sumprb = x;
                    let mut y = x;
                    let mut nll = nlm;
                    let found = 'search: loop {
                        let j = ((id - nlm) as f64 * (ia - nlm) as f64) as i64;
                        let lsp = j == 0;
                        if !lsp {
                            nlm += 1;
                            x = x * j as f64 / (nlm as f64 * (ii + nlm) as f64);
                            sumprb += x;
                            if sumprb >= u {
                                break 'search Some(nlm);
                            }
                        }
                        let mut lsm;
                        loop {
                            let j = (nll as f64 * (ii + nll) as f64) as i64;
                            lsm = j == 0;
                            if !lsm {
                                nll -= 1;
                                y = y * j as f64 / ((id - nll) as f64 * (ia - nll) as f64);
                                sumprb += y;
                                if sumprb >= u {
                                    break 'search Some(nll);
                                }
                                if !lsp {
                                    break;
                                }
                            }
                            if lsm {
                                break;
                            }
                        }
                        if lsp && lsm {
                            break None;
                        }
                    };
                    if let Some(v) = found {
                        break v;
                    }
                    u = sumprb * rng.random(&[1]).to_vec()[0];
                };
                table[l][m] = nlm_final;
                ia -= nlm_final;
                jwork[m] -= nlm_final;
            }
            table[l][nc - 1] = ia;
        }
        table[nr - 1][..nc - 1].copy_from_slice(&jwork[..nc - 1]);
        let placed: i64 = table[..nr - 1].iter().map(|r| r[nc - 1]).sum();
        table[nr - 1][nc - 1] = self.col[nc - 1] - placed;
        table
    }

    /// The log of the probability of `x`; `-inf` unless its margins are the fixed ones.
    ///
    /// # Errors
    /// `ValueError` for a table of the wrong shape or with a negative entry.
    pub fn logpmf(&self, x: &[Vec<i64>]) -> Result<f64> {
        if x.len() != self.row.len() || x.iter().any(|r| r.len() != self.col.len()) {
            return Err(value_error("shape of `x` must agree with `row` and `col`"));
        }
        if x.iter().flatten().any(|&v| v < 0) {
            return Err(value_error("`x` must contain only non-negative values"));
        }
        let rows_ok = x
            .iter()
            .zip(&self.row)
            .all(|(r, &s)| r.iter().sum::<i64>() == s);
        let cols_ok =
            (0..self.col.len()).all(|j| x.iter().map(|r| r[j]).sum::<i64>() == self.col[j]);
        if !(rows_ok && cols_ok) {
            return Ok(f64::NEG_INFINITY);
        }
        let lnfac = |v: i64| gammaln(v as f64 + 1.0);
        Ok(self.row.iter().map(|&v| lnfac(v)).sum::<f64>()
            + self.col.iter().map(|&v| lnfac(v)).sum::<f64>()
            - lnfac(self.total)
            - x.iter().flatten().map(|&v| lnfac(v)).sum::<f64>())
    }

    /// The probability of `x`.
    ///
    /// # Errors
    /// As [`RandomTable::logpmf`].
    pub fn pmf(&self, x: &[Vec<i64>]) -> Result<f64> {
        Ok(self.logpmf(x)?.exp())
    }

    /// The mean table `row_i col_j / n`.
    #[must_use]
    pub fn mean(&self) -> Vec<Vec<f64>> {
        self.row
            .iter()
            .map(|&r| {
                self.col
                    .iter()
                    .map(|&c| r as f64 * c as f64 / self.total as f64)
                    .collect()
            })
            .collect()
    }
}
