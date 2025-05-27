#[cfg(test)]
mod tests {
    use lapack_rs::labad;
    
    #[test] fn test_noop() {
        // no-op function
        let (mut small, mut large) = (2., 5.);
        labad::slabad(&mut small, &mut large);
        
        let (mut small, mut large) = (2., 5.);
        labad::dlabad(&mut small, &mut large);
    }
}
