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
