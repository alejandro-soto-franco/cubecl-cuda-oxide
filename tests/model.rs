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
