//! Compare a 512-row MLP and its constituent operations on the two CUDA backends.

use std::{env, hint::black_box, time::Instant};

use burn_backend::{
    Backend, TensorData,
    ops::{ActivationOps, FloatTensorOps},
    read_sync,
    tensor::FloatTensor,
};
use burn_cuda::Cuda;
use forge_ptx::{ForgePtx, ops};

const ROWS: usize = 512;
const INPUTS: usize = 1024;
const HIDDEN: usize = 1024;
const OUTPUTS: usize = 512;

#[derive(Clone, Copy)]
enum Case {
    Matmul,
    Rows,
    Columns,
    Mlp,
    Rewritten,
    Tf32Matmul,
    Tf32Mlp,
    F32Mlp,
}

fn host_data(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 24) as f32 - 127.5) / 4096.0
        })
        .collect()
}

struct Workload<B: Backend> {
    x: FloatTensor<B>,
    w1: FloatTensor<B>,
    w2: FloatTensor<B>,
    b1: FloatTensor<B>,
    b2: FloatTensor<B>,
}

impl<B: Backend> Workload<B> {
    fn new(device: &B::Device) -> Self {
        let upload = |rows, cols, seed| {
            B::float_from_data(
                TensorData::new(host_data(rows * cols, seed), [rows, cols]),
                device,
            )
        };
        Self {
            x: upload(ROWS, INPUTS, 7),
            w1: B::float_swap_dims(upload(HIDDEN, INPUTS, 11), 0, 1),
            w2: B::float_swap_dims(upload(OUTPUTS, HIDDEN, 19), 0, 1),
            b1: upload(1, HIDDEN, 23),
            b2: upload(1, OUTPUTS, 29),
        }
    }
}

fn forge(w: &Workload<ForgePtx>, case: Case) -> ops::Tensor {
    match case {
        Case::Matmul => ops::matmul(&w.x, &w.w1).unwrap(),
        Case::Tf32Matmul => ops::tf32_linear(&w.x, &w.w1, None, false).unwrap(),
        Case::Tf32Mlp => ops::sum_dim(&forge_tf32_logits(w), 0).unwrap(),
        Case::Rows => ops::sum_dim(&w.x, 1).unwrap(),
        Case::Columns => ops::sum_dim(&w.x, 0).unwrap(),
        Case::Mlp | Case::F32Mlp => ops::sum_dim(&forge_logits(w), 0).unwrap(),
        Case::Rewritten => {
            let hidden =
                ops::bias_activation(&ops::matmul(&w.x, &w.w1).unwrap(), &w.b1, true).unwrap();
            ops::linear_column_sums(&hidden, &w.w2, &w.b2).unwrap()
        }
    }
}

fn stock(w: &Workload<Cuda>, case: Case) -> FloatTensor<Cuda> {
    match case {
        Case::Matmul | Case::Tf32Matmul => Cuda::float_matmul(w.x.clone(), w.w1.clone()),
        Case::Rows => Cuda::float_sum_dim(w.x.clone(), 1),
        Case::Columns => Cuda::float_sum_dim(w.x.clone(), 0),
        Case::Mlp | Case::Tf32Mlp => Cuda::float_sum_dim(stock_logits(w, Cuda::float_matmul), 0),
        Case::F32Mlp => Cuda::float_sum_dim(stock_logits(w, stock_f32_matmul), 0),
        Case::Rewritten => {
            let hidden = Cuda::relu(Cuda::float_add(
                stock_f32_matmul(w.x.clone(), w.w1.clone()),
                w.b1.clone(),
            ));
            let reduced = Cuda::float_sum_dim(hidden, 0);
            let bias = Cuda::float_mul_scalar(w.b2.clone(), (ROWS as f32).into());
            Cuda::float_add(stock_f32_matmul(reduced, w.w2.clone()), bias)
        }
    }
}

// CubeK's stock CUDA scalar strategy avoids the default TF32 staging.
fn stock_f32_matmul(lhs: FloatTensor<Cuda>, rhs: FloatTensor<Cuda>) -> FloatTensor<Cuda> {
    use burn_backend::{DType, cubecl::dtype_to_storage_type};
    use cubek::{
        matmul::{
            definition::{MatmulElems, MatmulGlobalElems},
            launch::{Strategy, launch_ref},
        },
        std::InputBinding,
    };
    let dtype = dtype_to_storage_type(DType::F32);
    let out = burn_cubecl::kernel::matmul::init_matmul_output(&lhs, &rhs, DType::F32);
    let mut types = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: dtype,
        rhs: dtype,
        out: dtype,
    });
    launch_ref(
        &Strategy::Naive,
        &out.client,
        InputBinding::new(lhs.binding(), dtype),
        InputBinding::new(rhs.binding(), dtype),
        out.clone().binding(),
        &mut types,
    )
    .unwrap();
    out
}

fn forge_logits(w: &Workload<ForgePtx>) -> ops::Tensor {
    let hidden = ops::bias_activation(&ops::matmul(&w.x, &w.w1).unwrap(), &w.b1, true).unwrap();
    ops::bias_activation(&ops::matmul(&hidden, &w.w2).unwrap(), &w.b2, false).unwrap()
}

fn forge_tf32_logits(w: &Workload<ForgePtx>) -> ops::Tensor {
    let hidden = ops::tf32_linear(&w.x, &w.w1, Some(&w.b1), true).unwrap();
    ops::tf32_linear(&hidden, &w.w2, Some(&w.b2), false).unwrap()
}

fn stock_logits(
    w: &Workload<Cuda>,
    matmul: impl Fn(FloatTensor<Cuda>, FloatTensor<Cuda>) -> FloatTensor<Cuda>,
) -> FloatTensor<Cuda> {
    let hidden = Cuda::relu(Cuda::float_add(
        matmul(w.x.clone(), w.w1.clone()),
        w.b1.clone(),
    ));
    Cuda::float_add(matmul(hidden, w.w2.clone()), w.b2.clone())
}

fn measure<B: Backend>(
    device: &B::Device,
    kind: &str,
    reps: usize,
    run: impl Fn() -> FloatTensor<B>,
) {
    B::sync(device).unwrap();
    let start = Instant::now();
    let output = run();
    B::sync(device).unwrap();
    let first = start.elapsed();
    black_box(output);
    if kind == "cold" {
        println!("first_use_ms={:.6}", first.as_secs_f64() * 1000.0);
        return;
    }
    for _ in 0..5 {
        black_box(run());
        B::sync(device).unwrap();
    }
    // SAFETY: The driver's retained primary context belongs to the same GPU
    // used by both runtimes. Nsight only captures between these calls.
    let context = (kind == "trace").then(|| cudarc::driver::CudaContext::new(0).unwrap());
    if let Some(context) = &context {
        context.bind_to_thread().unwrap();
        unsafe { cudarc::driver::sys::cuProfilerStart().result().unwrap() };
    }
    let start = Instant::now();
    for _ in 0..reps {
        black_box(run());
        B::sync(device).unwrap();
    }
    let elapsed = start.elapsed();
    if context.is_some() {
        unsafe { cudarc::driver::sys::cuProfilerStop().result().unwrap() };
    }
    println!(
        "warm_sync_wall_ms={:.6} iterations={reps}",
        elapsed.as_secs_f64() * 1000.0 / reps as f64
    );
}

fn download<B: Backend>(tensor: FloatTensor<B>) -> Vec<f32> {
    read_sync(B::float_into_data(tensor))
        .unwrap()
        .to_vec()
        .unwrap()
}

fn parity(case: Case) {
    let f = Workload::new(&Default::default());
    let s = Workload::new(&Default::default());
    if matches!(case, Case::Mlp | Case::Tf32Mlp | Case::F32Mlp) {
        let matmul = if matches!(case, Case::F32Mlp) {
            stock_f32_matmul
        } else {
            Cuda::float_matmul
        };
        compare(
            "logits",
            download::<ForgePtx>(if matches!(case, Case::Tf32Mlp) {
                forge_tf32_logits(&f)
            } else {
                forge_logits(&f)
            }),
            download::<Cuda>(stock_logits(&s, matmul)),
            2e-5,
        );
    }
    let atol = match case {
        Case::Matmul | Case::Tf32Matmul => 1e-4,
        Case::Mlp | Case::Tf32Mlp | Case::F32Mlp | Case::Rewritten => 3e-4,
        _ => 2e-5,
    };
    if matches!(case, Case::Rewritten) {
        compare(
            "rewrite versus original ForgePTX",
            download::<ForgePtx>(forge(&f, case)),
            download::<ForgePtx>(forge(&f, Case::Mlp)),
            3e-4,
        );
    }
    compare(
        "output",
        download::<ForgePtx>(forge(&f, case)),
        download::<Cuda>(stock(&s, case)),
        atol,
    );
}

fn compare(label: &str, got: Vec<f32>, expected: Vec<f32>, atol: f32) {
    assert_eq!(got.len(), expected.len());
    let mut max = 0.0f32;
    for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
        let error = (a - b).abs();
        max = max.max(error);
        assert!(
            error <= atol + 2e-3 * b.abs(),
            "element {i}: {a} vs {b}, error {error}"
        );
    }
    println!("{label}: values={} max_abs_error={max:e}", got.len());
}

fn main() {
    let args: Vec<_> = env::args().collect();
    assert!(
        (4..=5).contains(&args.len()),
        "usage: benchmark forge|stock|parity matmul|rows|cols|mlp|rewrite|tf32-matmul|tf32-mlp|f32-mlp cold|warm|trace [iterations]"
    );
    let kind = args[3].as_str();
    assert!(matches!(kind, "cold" | "warm" | "trace"));
    let case = match args[2].as_str() {
        "matmul" => Case::Matmul,
        "rows" => Case::Rows,
        "cols" => Case::Columns,
        "mlp" => Case::Mlp,
        "rewrite" => Case::Rewritten,
        "tf32-matmul" => Case::Tf32Matmul,
        "tf32-mlp" => Case::Tf32Mlp,
        "f32-mlp" => Case::F32Mlp,
        _ => panic!("unknown workload"),
    };
    let reps = args
        .get(4)
        .map_or(40, |s| s.parse().expect("positive iteration count"));
    assert!(reps > 0);
    match args[1].as_str() {
        "forge" => {
            let device = Default::default();
            let workload = Workload::new(&device);
            measure::<ForgePtx>(&device, kind, reps, || forge(&workload, case));
        }
        "stock" => {
            let device = Default::default();
            let workload = Workload::new(&device);
            measure::<Cuda>(&device, kind, reps, || stock(&workload, case));
        }
        "parity" => parity(case),
        _ => panic!("unknown backend"),
    }
}
