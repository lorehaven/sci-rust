//! Unit tests for `ilaver`.

#[cfg(test)]
mod tests {
    use lapack_rs::ilaver::ilaver;

    #[test]
    fn reports_the_reference_tree_version() {
        assert_eq!(ilaver(), (3, 12, 1));
    }
}
