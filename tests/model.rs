use burn_backend::{
    Backend, FloatDType, TensorData, ops::FloatTensorOps, read_sync, tensor::FloatTensor,
};
use forge_ptx::{ForgePtx, ops};

fn upload<B: Backend>(data: &[f32], shape: [usize; 2]) -> FloatTensor<B>
where
    B::Device: Default,
{
    B::float_from_data(TensorData::new(data.to_vec(), shape), &B::Device::default())
}

fn download<B: Backend>(tensor: FloatTensor<B>) -> Vec<f32> {
    read_sync(B::float_into_data(tensor))
        .unwrap()
        .to_vec()
        .unwrap()
}

#[test]
fn strided_matmul_and_sum() {
    let lhs = upload::<ForgePtx>(&[1., 4., 2., 5., 3., 6.], [3, 2]);
    let lhs = ForgePtx::float_swap_dims(lhs, 0, 1);
    let rhs = upload::<ForgePtx>(&[1., 2., 3., 4., 5., 6.], [2, 3]);
    let rhs = ForgePtx::float_swap_dims(rhs, 0, 1);
    let product = ops::matmul(&lhs, &rhs).unwrap();
    assert_eq!(download::<ForgePtx>(product), [14., 32., 32., 77.]);
    assert_eq!(
        download::<ForgePtx>(ops::sum_dim(&lhs, 0).unwrap()),
        [5., 7., 9.]
    );
    assert_eq!(
        download::<ForgePtx>(ops::sum_dim(&lhs, 1).unwrap()),
        [6., 15.]
    );
    assert!(ops::sum_dim(&lhs, 2).is_err());
    assert!(ops::matmul(&lhs, &lhs).is_err());
}

#[test]
fn empty_reduction_and_partial_block() {
    let empty = ForgePtx::float_empty([3, 0].into(), &Default::default(), FloatDType::F32);
    assert_eq!(
        download::<ForgePtx>(ops::sum_dim(&empty, 1).unwrap()),
        [0.; 3]
    );
    assert_eq!(download::<ForgePtx>(ops::sum(&empty).unwrap()), [0.]);

    let values: Vec<_> = (0..258).map(|i| i as f32 - 80.0).collect();
    let lhs = upload::<ForgePtx>(&values, [129, 2]);
    let weights = upload::<ForgePtx>(&[2., -3.], [2, 1]);
    let expected: Vec<_> = values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| 2. * x[0] - 3. * x[1])
        .collect();
    let output = ops::matmul(&lhs, &weights).unwrap();
    assert_eq!(download::<ForgePtx>(output), expected);
}

#[test]
fn tiled_products_and_sums_cover_odd_dimensions() {
    const M: usize = 19;
    const K: usize = 37;
    const N: usize = 23;
    let a: Vec<_> = (0..M * K).map(|i| (i % 11) as f32 - 5.).collect();
    let b: Vec<_> = (0..K * N).map(|i| (i % 7) as f32 - 3.).collect();
    let x = upload::<ForgePtx>(&a, [M, K]);
    let y = upload::<ForgePtx>(&b, [K, N]);
    let result = download::<ForgePtx>(ops::matmul(&x, &y).unwrap());
    for (row, values) in result.chunks(N).enumerate() {
        for (col, actual) in values.iter().enumerate() {
            let expected: f32 = (0..K).map(|k| a[row * K + k] * b[k * N + col]).sum();
            assert_eq!(*actual, expected, "row {row}, column {col}");
        }
    }

    let col_sums: Vec<f32> = (0..K)
        .map(|col| (0..M).map(|row| a[row * K + col]).sum())
        .collect();
    let row_sums: Vec<f32> = a.chunks(K).map(|row| row.iter().sum()).collect();
    assert_eq!(download::<ForgePtx>(ops::sum_dim(&x, 0).unwrap()), col_sums);
    assert_eq!(download::<ForgePtx>(ops::sum_dim(&x, 1).unwrap()), row_sums);
}

#[test]
fn tf32_odd_tiles_with_bias_and_relu_match_cpu() {
    const M: usize = 19;
    const K: usize = 21;
    const N: usize = 35;
    let a: Vec<f32> = (0..M * K).map(|i| (i % 11) as f32 - 5.).collect();
    let b: Vec<f32> = (0..K * N).map(|i| (i % 7) as f32 - 3.).collect();
    let bias: Vec<f32> = (0..N).map(|i| (i % 13) as f32 - 6.).collect();
    let input = upload::<ForgePtx>(&a, [M, K]);
    let weights = ForgePtx::float_swap_dims(upload::<ForgePtx>(&b, [N, K]), 0, 1);
    let bias_gpu = upload::<ForgePtx>(&bias, [1, N]);
    let got =
        download::<ForgePtx>(ops::tf32_linear(&input, &weights, Some(&bias_gpu), true).unwrap());
    for (row, values) in got.chunks(N).enumerate() {
        for (col, actual) in values.iter().enumerate() {
            let expected = (0..K).map(|k| a[row * K + k] * b[col * K + k]).sum::<f32>() + bias[col];
            assert_eq!(*actual, expected.max(0.0), "row {row}, column {col}");
        }
    }
}

#[test]
fn tf32_operands_round_before_multiplication() {
    let input = upload::<ForgePtx>(&[1.0003], [1, 1]);
    let weight = upload::<ForgePtx>(&[1.0003], [1, 1]);
    let output = ops::tf32_linear(&input, &weight, None, false).unwrap();
    assert_eq!(download::<ForgePtx>(output), [1.0]);
}

#[test]
fn tf32_full_tiles_match_rounded_cpu_reference() {
    const M: usize = 64;
    const K: usize = 64;
    const N: usize = 128;
    let input: Vec<_> = (0..M * K)
        .map(|i| ((i * 17 % 179) as f32 - 84.0) / 139.0)
        .collect();
    let weights: Vec<_> = (0..N * K)
        .map(|i| ((i * 19 % 173) as f32 - 80.0) / 151.0)
        .collect();
    let bias: Vec<_> = (0..N).map(|i| (i as f32 - 71.0) / 71.0).collect();
    let x = upload::<ForgePtx>(&input, [M, K]);
    let w = ForgePtx::float_swap_dims(upload::<ForgePtx>(&weights, [N, K]), 0, 1);
    let b = upload::<ForgePtx>(&bias, [1, N]);
    let output = download::<ForgePtx>(ops::tf32_linear(&x, &w, Some(&b), true).unwrap());

    // Round finite test inputs to nearest, ties to even, by dropping 13 fraction bits.
    let round_tf32 = |value: f32| {
        let bits = value.to_bits();
        f64::from(f32::from_bits(
            (bits + 0xfff + ((bits >> 13) & 1)) & !0x1fff,
        ))
    };
    assert_eq!(output.len(), M * N);
    for (row, values) in output.as_chunks::<N>().0.iter().enumerate() {
        for (col, &actual) in values.iter().enumerate() {
            let dot = (0..K)
                .map(|k| round_tf32(input[row * K + k]) * round_tf32(weights[col * K + k]))
                .sum::<f64>();
            let expected = (dot as f32 + bias[col]).max(0.0);
            assert!(
                (expected - actual).abs() < 2e-6,
                "row {row}, column {col}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn column_sum_rewrite_matches_materialised_linear_layer() {
    let hidden = upload::<ForgePtx>(&[1., -2., 3., 4., -5., 6.], [3, 2]);
    let weights = upload::<ForgePtx>(&[2., -1., 3., 5.], [2, 2]);
    let bias = upload::<ForgePtx>(&[7., -2.], [1, 2]);
    let product = ops::matmul(&hidden, &weights).unwrap();
    let logits = ops::bias_activation(&product, &bias, false).unwrap();
    let expected = download::<ForgePtx>(ops::sum_dim(&logits, 0).unwrap());
    let result = ops::linear_column_sums(&hidden, &weights, &bias).unwrap();
    assert_eq!(download::<ForgePtx>(result), expected);
}
