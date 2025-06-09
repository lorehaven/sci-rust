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
#![cfg_attr(test, deny(rust_2018_idioms))]

#[cfg(test)]
mod test_suite {
    
    #[test]
    const fn test_stub() {}
    
    mod array;
    mod display;
    mod index;
    mod ops {
        mod iter;
        mod meta;
        mod operators;
        mod zero_one;
    }
}
mod shared {
    mod compare;
}
