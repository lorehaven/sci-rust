//! fortran-array - implementation of Fortran-style arrays in Rust

#![forbid(unsafe_code)]
#![deny(clippy::all)]
#![deny(clippy::cargo)]
#![deny(clippy::complexity)]
#![deny(clippy::correctness)]
#![deny(clippy::nursery)]
#![deny(clippy::pedantic)]
#![deny(clippy::perf)]
#![deny(clippy::style)]
#![deny(clippy::suspicious)]
#![allow(missing_docs)] // docs - to be added on later stage
#![allow(missing_debug_implementations)] // docs - to be added on later stage
#![allow(clippy::missing_panics_doc)] // docs - to be added on later stage
#![cfg_attr(test, deny(rust_2018_idioms))]

pub mod display;
pub mod indexing;
pub mod masking;
pub mod slicing;

#[derive(Clone, Debug)]
pub struct FortranArray {
    data: Vec<f64>,
    shape: Vec<usize>,
}

impl Default for FortranArray {
    fn default() -> Self {
        Self {
            data: vec![],
            shape: vec![0],
        }
    }
}

impl FortranArray {
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn new(data: &[f64], shape: &[usize]) -> Self {
        assert!(shape.len() <= 2, "Only 1D and 2D arrays are supported");        
        Self {
            data: data.to_vec(),
            shape: shape.to_vec(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    
    #[must_use]
    pub fn data(&self) -> Vec<f64> {
        self.clone().data
    }
    
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        self.clone().shape
    }
    
    #[must_use]
    pub fn flatten(&self) -> Self {
        Self::new(&self.data, &[self.data.len()])
    }
}
