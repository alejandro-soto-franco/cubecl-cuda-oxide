//! Run a trained Iris classifier on ForgePTX and stock Burn CUDA.

use burn_backend::{
    Backend, TensorData,
    ops::{ActivationOps, FloatTensorOps},
    read_sync,
    tensor::FloatTensor,
};
use burn_cuda::Cuda;
use forge_ptx::{ForgePtx, ops};
use serde::Deserialize;

#[derive(Deserialize)]
struct Model {
    inputs: Vec<f32>,
    labels: Vec<usize>,
    weight1_transposed: Vec<f32>,
    bias1: Vec<f32>,
    weight2_transposed: Vec<f32>,
    bias2: Vec<f32>,
}

fn upload<B: Backend>(data: &[f32], rows: usize, cols: usize) -> FloatTensor<B>
where
    B::Device: Default,
{
    B::float_from_data(
        TensorData::new(data.to_vec(), [rows, cols]),
        &B::Device::default(),
    )
}

fn read<B: Backend>(value: FloatTensor<B>) -> Vec<f32> {
    read_sync(B::float_into_data(value))
        .unwrap()
        .to_vec()
        .unwrap()
}

fn oxide(model: &Model) -> (Vec<f32>, Vec<f32>) {
    type B = ForgePtx;
    let x = upload::<B>(&model.inputs, model.labels.len(), 4);
    let w1 = B::float_swap_dims(upload::<B>(&model.weight1_transposed, 16, 4), 0, 1);
    let w2 = B::float_swap_dims(upload::<B>(&model.weight2_transposed, 3, 16), 0, 1);
    let b1 = upload::<B>(&model.bias1, 1, 16);
    let b2 = upload::<B>(&model.bias2, 1, 3);
    let hidden = ops::bias_activation(&ops::matmul(&x, &w1).unwrap(), &b1, true).unwrap();
    let logits = ops::bias_activation(&ops::matmul(&hidden, &w2).unwrap(), &b2, false).unwrap();
    let sums = ops::sum_dim(&logits, 0).unwrap();
    (read::<B>(logits), read::<B>(sums))
}

fn stock(model: &Model) -> (Vec<f32>, Vec<f32>) {
    type B = Cuda;
    let x = upload::<B>(&model.inputs, model.labels.len(), 4);
    let w1 = B::float_swap_dims(upload::<B>(&model.weight1_transposed, 16, 4), 0, 1);
    let w2 = B::float_swap_dims(upload::<B>(&model.weight2_transposed, 3, 16), 0, 1);
    let b1 = upload::<B>(&model.bias1, 1, 16);
    let b2 = upload::<B>(&model.bias2, 1, 3);
    let hidden = B::relu(B::float_add(B::float_matmul(x, w1), b1));
    let logits = B::float_add(B::float_matmul(hidden, w2), b2);
    let sums = B::float_sum_dim(logits.clone(), 0);
    (read::<B>(logits), read::<B>(sums))
}

/// Independent reference using f64 dot products over the stored f32 weights.
fn cpu(model: &Model) -> Vec<f32> {
    let mut results = Vec::new();
    for input in model.inputs.as_chunks::<4>().0.iter() {
        let hidden: Vec<_> = model
            .weight1_transposed
            .as_chunks::<4>()
            .0
            .iter()
            .zip(&model.bias1)
            .map(|(weights, &bias)| {
                let sum: f64 = input
                    .iter()
                    .zip(weights)
                    .map(|(&x, &w)| f64::from(x) * f64::from(w))
                    .sum();
                (sum + f64::from(bias)).max(0.0)
            })
            .collect();
        for (weights, &bias) in model
            .weight2_transposed
            .as_chunks::<16>()
            .0
            .iter()
            .zip(&model.bias2)
        {
            let sum: f64 = hidden
                .iter()
                .zip(weights)
                .map(|(&x, &w)| x * f64::from(w))
                .sum();
            results.push((sum + f64::from(bias)) as f32);
        }
    }
    results
}

fn check_close(actual: &[f32], expected: &[f32], atol: f32) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut maximum = 0.0f32;
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= atol + 2e-6 * expected.abs(),
            "element {i}: {actual} vs {expected}"
        );
        maximum = maximum.max(error);
    }
    maximum
}

fn labels(logits: &[f32]) -> Vec<usize> {
    logits
        .as_chunks::<3>()
        .0
        .iter()
        .map(|scores| {
            (0..3)
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap()
        })
        .collect()
}

fn run() {
    let model: Model =
        serde_json::from_str(include_str!("../tests/fixtures/iris_mlp.json")).unwrap();
    let (actual, sums) = oxide(&model);
    let (reference, reference_sums) = stock(&model);
    let cpu_logits = cpu(&model);
    let cpu_sums: Vec<f32> = (0..3)
        .map(|i| cpu_logits.iter().skip(i).step_by(3).sum())
        .collect();
    let cpu_error = check_close(&actual, &cpu_logits, 2e-5);
    check_close(&sums, &cpu_sums, 1e-4);
    let logit_error = check_close(&actual, &reference, 1e-2);
    let sum_error = check_close(&sums, &reference_sums, 8e-2);
    let predictions = labels(&actual);
    assert_eq!(predictions, labels(&reference));
    let correct = predictions
        .iter()
        .zip(&model.labels)
        .filter(|(a, b)| a == b)
        .count();
    assert!(
        correct >= 27,
        "only {correct} held-out predictions matched labels"
    );
    println!(
        "{}/{} held-out rows classified correctly. Max absolute error versus stock CUDA: logits={logit_error:e}, column sums={sum_error:e}. CPU reference logits={cpu_error:e}",
        correct,
        model.labels.len()
    );
}

fn main() {
    run();
}

#[test]
fn trained_iris_matches_stock_burn_cuda() {
    run();
}
