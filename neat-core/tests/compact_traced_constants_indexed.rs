//! The packed transport must preserve the same frozen batch fold.
use neat_core::compact_traced_constants::fold_traced_constants_indexed;

#[test]
fn packed_fold_preserves_chained_values_original_rows_and_remapped_endpoints() {
    let result = fold_traced_constants_indexed(
        2,
        2,
        &[0.0, 0.0, 0.5, 0.125, -0.75, 0.25, -0.5],
        &[0; 7],
        &[0, 0, 2, 2, 3, 2, 4, 1, 3, 4, 2],
        &[2, 3, 3, 4, 5, 5, 5, 6, 6, 6, 6],
        &[0.0, 2.0, 0.5, 1.0, 0.5, 2.0, -1.0, 0.25, -1.0, 2.0, -0.5],
        &[4, 2],
        &[-0.25, 0.5],
    )
    .unwrap();
    assert_eq!(
        result,
        vec![
            5.0, 4.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.375, 5.0, 1.5, 6.0, -1.25, 1.0, 0.0, 2.0,
            4.0, 2.0, 3.0, 7.0, 1.0, 4.0, 8.0, 2.0, 4.0, 2.0, 0.5, 4.0, 3.0, 4.0, 5.0, 6.0, 4.0,
            -0.25, 2.0, 5.0, 6.0
        ]
    );
}

#[test]
fn packed_boundary_refuses_malformed_buffers_indices_and_nonfinite_parameters() {
    assert!(
        fold_traced_constants_indexed(1, 1, &[0.0, 0.0], &[0], &[], &[], &[], &[], &[]).is_err()
    );
    assert!(
        fold_traced_constants_indexed(1, 1, &[0.0, 0.0], &[0, 0], &[0], &[2], &[1.0], &[], &[])
            .is_err()
    );
    assert!(
        fold_traced_constants_indexed(
            1,
            1,
            &[0.0, 0.0],
            &[0, 0],
            &[0],
            &[1],
            &[f64::NAN],
            &[],
            &[]
        )
        .is_err()
    );
    assert!(
        fold_traced_constants_indexed(1, 1, &[0.0, 0.0], &[0, 0], &[], &[], &[], &[1], &[0.0])
            .is_err()
    );
    assert!(
        fold_traced_constants_indexed(1, 1, &[0.0, 0.0], &[0, 0], &[1], &[1], &[1.0], &[], &[])
            .is_err()
    );
    assert!(
        fold_traced_constants_indexed(0, 1, &[0.0, 0.0], &[0, 0], &[], &[], &[], &[], &[]).is_err()
    );
}
