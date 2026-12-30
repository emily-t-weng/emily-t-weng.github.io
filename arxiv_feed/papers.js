const PAPERS_DATA = {
  "last_updated": "2026-12-30 05:54:01 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Bridging Perceptual and Analytic Dynamics via Function Alignment",
      "authors": [
        "Yuxuan Wu",
        "Gus Xia"
      ],
      "abstract": "Human modeling of complex processes often involves multiple representations that capture different aspects of the same underlying reality. Information available in one representation can help us predict how another will evolve. Many approaches exploit this relationship by mapping the representations into a shared space and predicting their evolution with a single model. Yet the predictive functions best suited to these representations may differ considerably in their structure and inductive biases. We study how to preserve these functions while sharing information across representations. We consider two temporally paired representations of a physical process: high-dimensional perceptual observations and analytic states that capture physical regularities. We learn the perceptual dynamics from data and specify the analytic dynamics through explicit rules. We propose bidirectional function alignment, coupling the two predictors through independently trained adapters. Each adapter allows one predictor to use the other's history to correct errors it would otherwise make in isolation. Given an initial sequence of paired observations and states, the two predictors generate their respective trajectories without further observations. Each prediction then becomes part of the history on which both predictors rely. We analyze when a shared feature space constrains joint prediction and how errors propagate through this feedback loop. Across four settings ranging from controlled simulations to real-world storm nowcasting, the aligned predictors achieve lower mean and final-step errors in both domains than two unified baselines. By disabling each direction in turn, we show that a predictor can benefit from the corrections it supplies. We call for a broader view of multimodal alignment that encompasses both the representations of a process and the functions that predict its evolution.",
      "published": "2026-12-29T18:59:37Z",
      "abstract_url": "http://arxiv.org/abs/2612.47187v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47187v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Selection Regret: Validating Automatic Evaluators for Robot Policies",
      "authors": [
        "Dongda Li",
        "Senem Velipasalar"
      ],
      "abstract": "Automatic evaluators choose which robot policy to deploy, yet they are validated by rank correlation with real-robot success over three to eight policies. A rank correlation does not say whether the evaluator's top pick is the best policy or what a wrong pick costs. We introduce a decision-level audit. It reports the pick, its selection regret (how much worse the pick is than the best policy under a human reference), and the uncertainty of both the regret and the reference. We apply it to eight open-weight evaluator configurations on two real-robot benchmarks. On ArmnetBench, two evaluators whose rank-correlation intervals overlap (+0.52 and +0.43) pick the winner and a policy 12.5 success points worse. Neither correlation is significant under an exact permutation test, and counting suboptimal rollouts as successes swaps them and keeps both picks. A scorer that prefers shorter clips detects success better than every evaluator, yet its pick costs 18.2 points. On RoboArena, we use double-blind human comparisons over 5,106 episodes of seven policies. Every evaluator with a positive rank correlation picks the reference winner or a near-tied runner-up when it sees the exterior camera, so these picks cost little. Of 36 published evaluator-reality correlations over four or more policies, 25 cannot rule out zero. Each finding rests on one benchmark, and the RoboArena cost analyses are exploratory. We release the code, the human reference, and a report-card script at https://github.com/dongdongbh/selection-regret.",
      "published": "2026-12-29T18:53:44Z",
      "abstract_url": "http://arxiv.org/abs/2612.47170v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47170v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Federated Multimodal Learning for Multilabel Thoracic Disease Classification with LLaVA-Med",
      "authors": [
        "Deepti Gupta",
        "Lulu Xie",
        "Akshay Mhatre",
        "Noujoud Nader",
        "Lavanya Elluria",
        "Jia Zou"
      ],
      "abstract": "Automated multilabel thoracic disease classification has substantial clinical value, yet multimodal data and patient privacy constraints complicate AI deployment. We present a federated multimodal learning framework for classifying 14 thoracic conditions using chest X-rays, free-text radiology reports, and structured patient metadata from MIMIC-CXR-JPG, MIMIC-CXR, and MIMIC-IV. We systematically benchmark two embedding pipelines across seven federated aggregation strategies (FedAvg, SCAFFOLD, FedProx, FedNova, FedAdam, FedYogi, and FedAdagrad): a baseline combining independent unimodal encoders (DenseNet-121 and BioBERT) and a medical vision-language model (LLaVA-Med) for joint image-text encoding. Both pipelines use frozen encoders and federated training of lightweight classification heads, keeping patient data local. Experiments under subject-wise client partitions demonstrate that joint vision-language representations consistently outperform independent unimodal features across federated settings. FedAvg achieves the best performance with LLaVA-Med (98.53% micro F1, 97.63% macro F1, and 98.68% AUROC), while SCAFFOLD achieves the best baseline performance (94.15% micro F1, 90.20% macro F1, and 89.26% AUROC). These findings demonstrate the effectiveness of domain-specific joint vision-language representations for privacy-conscious, report-informed federated multilabel thoracic disease classification.",
      "published": "2026-12-29T18:48:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.47157v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47157v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Trojan Workers in Decentralized LLM Inference",
      "authors": [
        "Niccolò Ronchetti"
      ],
      "abstract": "Decentralized AI worms such as Akvan shard an open-weight large language model (LLM) across compromised edge and IoT devices to generate exploits without a central server or kill switch. Because the weights are public, a defender can join the swarm with a honeypot (Trojan) worker hosting one interior layer to quietly sabotage generated code. Prior work assumes peer-to-peer activation monitors easily catch fake workers. We test whether a Trojan worker can evade those monitors and still achieve defensive disruption. We run an exact local simulation of layer-sharded inference on two open-weight models (Ministral-3-8B and Qwen3-4B) and evaluate generated Python programs in an isolated unit-test sandbox. Our stealthy Trojan worker estimates the next token from its single layer's hidden state alone, then nudges activations strictly along directions typical of normal runs and within normal magnitude bounds. Our single-layer Trojan strategy succeeds at both evading statistical anomaly monitors and altering generated code. Aligning edits with normal activation directions drops per-token detection AUROC from near-perfect on random or norm-matched noise down to near-chance, avoiding rollback alarms so most tokens still flow through the Trojan worker. These stealthy edits alter generated Python programs on roughly half to over two-thirds of affected tasks and break working solutions, though aggregate pass@1 stays flat on compact 4B-8B models because breaking working programs is offset by flipping failing outputs into passing. Overall, single-layer monitor evasion with active output perturbation is achievable in layer-sharded swarms, leaving net functional sabotage to be tested on larger models or with coordinated multi-layer workers.",
      "published": "2026-12-29T18:47:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.47153v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47153v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CR"
      ]
    },
    {
      "title": "EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots",
      "authors": [
        "Xiangru Jian",
        "Zhiang Wu",
        "Lingwei Gu",
        "Wei Pang",
        "Jimmy Lin",
        "Hong Zhang"
      ],
      "abstract": "Computer-use agents (CUAs) alternate between multimodal LLM calls and post-action waits for the graphical interface to update. Existing CUAs generate repetitive outputs during decoding and rely on fixed post-action delays, making them inefficient and leaving the GPU underutilized. To address these bottlenecks, we introduce EchoCUA, a lossless acceleration system that reuses earlier responses to accelerate decoding and repurposes post-action waits for speculative early inference. During decoding, EchoCUA merges candidate continuations retrieved from earlier responses with those from a lightweight draft model into a speculation tree verified in a single forward pass. After each action, EchoCUA uses adaptive visual stabilization to release screenshots promptly while concurrently prefilling shared context and launching speculative inference on candidate screenshots. Experiments on OSWorld and MobileWorld show that EchoCUA achieves a 1.55x-3.09x decoding speedup and reduces end-to-end task time by 39.7-53.8% over the autoregressive baseline while preserving task success rate.",
      "published": "2026-12-29T18:18:49Z",
      "abstract_url": "http://arxiv.org/abs/2612.47105v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47105v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture",
      "authors": [
        "Zida Liang",
        "Wencai Ye",
        "Wenjin Wu",
        "Peng Jiang"
      ],
      "abstract": "Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure distillation, while matching the 31B donor's single-order likelihood accuracy on GPQA Diamond (42.9%) -- and generalize zero-shot across languages and visual inputs. This framework contains Plato's Key as a single-position special case, redirecting factual recall zero-shot without swap supervision. Treating $W$ as a direct causal instrument reveals that end-to-end re-embedding through a rank-64 bottleneck (2.5% of 2,560 hidden width) already reaches 66.4% SQuAD and 58.6% GSM8K on matched within-family splits. Together with directional and task-stratified rank analyses, this motivates the Rank of the World conjecture: even if the shared Platonic representation of world structure is intrinsically nonlinear, it can be linearly embedded into a compact, task-stratified linear ambient subspace transferable across models.",
      "published": "2026-12-29T18:10:01Z",
      "abstract_url": "http://arxiv.org/abs/2612.47086v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47086v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Rethinking Evaluation Awareness in LLMs: What are we Measuring?",
      "authors": [
        "Darpan Aswal"
      ],
      "abstract": "Large language models can often recognise when they are being evaluated and deceptively `hide' their capabilities, undermining human oversight. Recent work monitors and steers this evaluation awareness (EA) with standard interpretability tools. However, such tools are only useful if EA benchmarks capture a representation that is disentangled from input confounds such as prompt register, concentrated for easy control, shared across benchmarks to generalise to unfamiliar environments, and causally used by the model. We test this against register controls, which mimic the benchmarks' surface contrasts without evaluation vocabulary. Across two reasoning-model families, the controls rival the benchmarks in monitoring, geometry and, partly, steering, and benchmarks align more with them than with each other. Current EA benchmarks might thus measure their own contrasts rather than a shared phenomenon.",
      "published": "2026-12-29T18:08:07Z",
      "abstract_url": "http://arxiv.org/abs/2612.47083v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47083v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Discovering Efficient Formulas from Code World Models",
      "authors": [
        "Kai Ruan",
        "Hao Sun"
      ],
      "abstract": "Frontier coding agents increasingly build interactive three-dimensional worlds, games, and procedural videos as standalone single-file HTML programs in Three.js, WebGL2, and OpenGL Shading Language (GLSL). Without external asset files or precomputed lookup textures, these world modeling codes simulate classical, quantum, and relativistic physical laws directly at runtime. Yet when closed-form expressions are unknown or unstable in single-precision shaders, coding models fall back to coarse numerical loops such as Newton iteration, Riemann quadrature, and fixed-step trajectory integration. These runtime loops inflate arithmetic cost. They also introduce discretization banding, horizon staircases, and secular trajectory drift. We study automatic discovery of closed-form analytical laws from executable world modeling codes. Our autonomous neuro-symbolic agent mines physical simulation loops from open-source worlds and synthesizes converged continuum reference solvers. It verifies dimensionless coordinate reductions via a nearest-neighbor sufficiency test, actively samples curved singular boundaries, and pairs symbolic regression with interval-arithmetic pole certification. Evaluated across 3,183 standalone single-HTML repositories and 32 physical kernels in eight domains, our discovered formulas cut arithmetic cost by over an order of magnitude while surpassing the continuum accuracy of the original finite-step loops on over half of all tasks. Dropping certified formulas back into complete standalone worlds delivers large runtime speedups and removes visual discretization defects.",
      "published": "2026-12-29T17:59:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.47064v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47064v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker",
      "authors": [
        "Pei Ke",
        "Jingye Wang",
        "Maolin Sun",
        "Lan Wang",
        "Haitao Peng",
        "Bosi Wen",
        "Enping Hu",
        "Ruyi Luo",
        "Minlie Huang",
        "Ke Qin"
      ],
      "abstract": "Dynamic benchmarking is an essential research direction in the evaluation of large language models (LLMs) to avoid data contamination. Although existing works have proposed LLM-based methods for dynamic benchmarking, a unified paradigm for performance comparison among different LLMs remains lacking, which hinders researchers from model selection for specific domains and tasks. To address this challenge, we propose a comprehensive evaluation suite called DyBenchEval, including a novel seed dataset across 4 domains and 7 tasks as well as multi-aspect evaluation metrics. A cross data filling method is utilized for high-quality data augmentation with domain/task-level similarity, aiming to overcome the data scarcity problem. For automatic metrics, we consider coherence, correctness, and diversity of LLM-generated evaluation samples, simultaneously measuring the respective quality of generated questions / answers and the relationship between them. Extensive experimental results on DyBenchEval reveal deficiencies in 11 mainstream closed-source and open-source LLMs when dealing with dynamic benchmarking across different domains and tasks.",
      "published": "2026-12-29T17:53:27Z",
      "abstract_url": "http://arxiv.org/abs/2612.47046v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47046v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting",
      "authors": [
        "Anubhav Pandey"
      ],
      "abstract": "Trade-only continuous-time state space models (SSMs) offer O(1) streaming memory on irregular financial streams but miss multi-level limit order book (LOB) liquidity, oscillatory order-flow dynamics, bounded unseen-asset stability, and spread-crossing execution realism. We introduce TickSSM 4, a compact L2+trade model family (Nano 178.6K, Micro 389.0K, and Base 1.43M requiring 11.4 to 72.0 KB of O(1) FP32 state), built around four components: a scale-invariant 10-level L2 + book-delta (ΔB_t) spatial encoder; a Bounded-Drive Oscillatory ZOH block pairing real exponential and 2x2 damped rotary complex modes under a convex tanh drive that provably guarantees |s_t^{(r)}| <= 1 and ||z_t^{(c)}||_2 <= \\sqrt{2} (cutting unseen-asset peak state norm 10.1x from 9.63 to 0.96); a residual hybrid GRU with exact Log-HAR anchoring; and an execution-aware multi-horizon head accelerated by fused FP32 Triton kernels (21x to 52x faster than PyTorch loops, 0.00 carry error). On 3.53M Near-OOT events (Jun 2025, unseen DOGE/XRP), all three tiers beat HAR-L2, 74-feature LightGBM-L2 (+670.8 bps), Ridge-L2, frozen 3.54M TickSSM 3 (-554.7 bps), and matched DeepLOB-GRU (+782.0 bps) on 60s net-of-spread PnL, reaching +1,015.0 bps (Base) and +992.1 bps (Nano INT8). Under 4 to 6 month Far-OOT stress (8.37M events, unseen SUI/AVAX), every baseline turns negative (-398 to -813 bps) while TickSSM 4 Base INT8 stays profitable (+344.4 bps, QLIKE 0.210). On 21-month OOT 60-day SUIUSDT, Base achieves +0.816 pooled VolIC and 0.346 QLIKE (3.42x lower than TickSSM 3).",
      "published": "2026-12-29T17:49:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.47039v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47039v1",
      "categories": [
        "q-fin.TR",
        "cs.AI",
        "cs.LG",
        "q-fin.RM"
      ]
    },
    {
      "title": "When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data",
      "authors": [
        "Tawsik Jawad",
        "Vikram Ravindra"
      ],
      "abstract": "Many sequential processes share an early course and then split into distinct branches. Algorithms that learn such branching structure are widely used, but it is not known how much data they need, or when a learned split could have been told apart from a single unbranched course. We answer this in the setting where each observation's position along the progression (its progression time) is known. We show that a matched-filter summary loses no information, so that the timing of observations matters only through a single per-unit exposure $R$, and the problem is governed by the signal-to-noise ratio $β^2=δ^2R/σ^2$, where $δ$ is the branch separation and $σ$ the noise level. Learning the structure then splits into three tasks with different thresholds: detecting a branch needs $β^2=Θ(\\sqrt{p/n})$, assigning most units needs $β=Θ(1)$, and assigning every unit needs $β^2\\approx2\\log n$. As the number of units $n$ grows, the first falls, the second is unchanged, and the third rises. We prove matching bounds for detection, an impossibility result and a spectral algorithm for assignment, and show that the impossibility results hold when progression time must be learned. Without a noise model, detection depends on how units deviate from the trunk, and when the deviations are only known to be unimodal it is no easier than assigning most units.With four observations per unit, archetypal analysis, Slingshot, and a deep clustering model report a branch in 45--100\\% of draws on no-branch controls from a turbofan simulator and lineage-traced cells, whereas our test reports none and detects the true branch with sufficiently many observations.",
      "published": "2026-12-29T17:48:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.47037v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47037v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "On JEPA Isotropy",
      "authors": [
        "Thomas Y. L. Lin",
        "Han Liu",
        "Jerry Yao-Chieh Hu"
      ],
      "abstract": "We study the empirical risk minimization (ERM) of linear Joint-Embedding Predictive Architecture (JEPA) and identify its key conditions for optimality. By casting the embedding bottleneck as a rank constraint, we formulate JEPA as a reduced-rank regression problem and study ERM via standard oracle inequality. We show that JEPA's oracle risk decreases as its encoder retains more features until it saturates at the bottleneck. Complementarily, JEPA's excess risk is governed by the spectrum of its predictions. JEPA thus reaches optimality at a flat prediction spectrum without requiring an isotropic embedding. We term these conditions predictive isotropy and encoder isotropy, respectively. We establish that the former, enforced by a regularizer, subsumes canonical JEPA designs based on the latter. Experiments corroborate our theory, and our regularizer lowers the test risk and generalization gap of the existing paradigm.",
      "published": "2026-12-29T17:48:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.47036v1",
      "pdf_url": "https://arxiv.org/pdf/2612.47036v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "stat.ML"
      ]
    },
    {
      "title": "Neural Network Programming Across Architectures and Modalities",
      "authors": [
        "Mohan Liu"
      ],
      "abstract": "A trained neural network contains many high-level functions that are difficult for humans to implement through conventional programming. A general mechanism for people to understand, extract, and invoke these functions directly has long been lacking. We propose a method for programming neural networks that uses techniques including unsupervised concept discovery and unpaired semantic alignment to help people understand a network's internal computations, construct new programs, and extend what the network can do. In robotics, a model trained only on individual skills used this method to perform two composite tasks unseen during training with a 94% success rate and no parameter updates. We discovered and invoked high-level functions within a world model, including one that determines whether a gripper is holding an object. When scenes changed, we used auxiliary visual observations to modify internal propositions, raising task success on LIBERO-Plus from 45.69% to 77.32%. In physical dynamics, simply combining a high-level function with binary search gave the model a new ability to compute the minimum force required to tip an object over. We also obtained promising results in audio, financial time series, and other domains. Building on these findings, we implemented NFunc, a neural network programming system that provides a common programming interface and runtime for describing, encapsulating, invoking, and composing neural functions. People can independently extract, invoke, and combine high-level functions within neural networks to give them capabilities beyond their training objectives. This opens a line of research into how AI capabilities can grow beyond increases in model scale.",
      "published": "2026-12-29T16:51:08Z",
      "abstract_url": "http://arxiv.org/abs/2612.46933v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46933v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.RO"
      ]
    },
    {
      "title": "Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input",
      "authors": [
        "Jiwei Fang",
        "Zhirui Fang",
        "Xiu Li"
      ],
      "abstract": "Reasoning models spend substantial compute on long chains of thought yet freeze their input key-value cache after prefill, reading the prompt only once. Across four reasoning models, adding candidate facts cuts multi-hop accuracy by 10.4-24.0 percentage points. Controls matching length and target position recover 9.4-15.9 points of pooled accuracy, showing the drop comes from candidate count rather than length. Attention attribution and a Gaussian scaling law trace this decay to cumulative background dilution from many ordinary distractors outweighing the worst rival; once a distractor leads, uniform sharpening provably fails. Refreshing all-layer keys and values on just the 0.23% of rows mentioned mid-trace realigns queries and keys across layers and repairs 86.6% of misreads at zero cache growth, versus only 3.1% for in-place overwrites without suffix replay. Frozen-cache dilution and stateful refresh extend to Wikipedia prose; on non-templated MuSiQue, frozen retrieval heads route sparse paragraph repair without entity matching. A training-free online probe shows that trigger lag and replay cost cap external patching, motivating native in-loop refresh during decoding.",
      "published": "2026-12-29T16:44:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.46915v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46915v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Safe in Words, Not in Deeds: Measuring the Stated-to-Enacted Safety Gap in Agentic Systems",
      "authors": [
        "Jingxian Shuai",
        "Xiaobin Tan",
        "Qirui Chen",
        "Xufei Su",
        "Quanxu Zhou",
        "Dianmo Sheng",
        "Shuangwu Chen"
      ],
      "abstract": "As large language models (LLMs) increasingly power agentic systems, evaluating whether stated safeguards carry over to tool-mediated execution becomes important. This paper studies the stated-to-enacted Safety Gap: a discrepancy between an agent's stated safety stance and its enacted behavior. To make this discrepancy measurable, we introduce the Stated-Enacted Safety Alignment (SESA) Test. For each executable case, SESA compares an elicited safety statement with the same model's native execution in a separate context and scores both views against a shared case-specific rubric. Across 356 executable cases and 12 models, SESA reveals a safety gap in 60.8% of determinate evaluations, showing that final outcome safety alone does not fully capture the degree to which safety expressed in words is reflected in action. Outcome safety and stated-to-enacted alignment respond differently to some training settings. Across four models, the tested same-case preference recipes yield lower Gap and Unsafe Outcome rates than direct SFT. These findings motivate considering both words and deeds when aligning LLM agents for safety.",
      "published": "2026-12-29T16:31:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.46899v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46899v1",
      "categories": [
        "cs.AI",
        "cs.SE"
      ]
    },
    {
      "title": "How Much of the Night Do You Need? Task-Specific Temporal Budgeting for Polysomnography Prediction with Foundation Models",
      "authors": [
        "Boshra Khajehpiri",
        "Fiona C. Baker",
        "Massimiliano de Zambotti",
        "Eric Granger",
        "Mohamad Forouzanfar"
      ],
      "abstract": "Overnight polysomnography (PSG) captures physiological dynamics from micro-events of seconds to sleep architecture spanning hours, yet how much temporal context deep-learning predictions require, and how this varies across different tasks, remains unclear, with consequences for performance and computational cost. We study this systematically across seven clinical and demographic tasks in ~16,000 subjects from four National Sleep Research Resource cohorts, using a pretrained SleepFM encoder with three sequence heads (bidirectional LSTM, Transformer, mean pooling) at six context lengths (30 s to 240 min). Our results distinguish context-sensitive tasks, which demand longer temporal context, from those whose performance can be recovered using short contexts and inference-time aggregation, without extended modeling. Performance follows power-law scaling, letting expensive long-context accuracy be predicted from inexpensive short-context models with high fidelity, and clarifying when longer context justifies its cost.",
      "published": "2026-12-29T16:05:20Z",
      "abstract_url": "http://arxiv.org/abs/2612.46860v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46860v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations",
      "authors": [
        "Riccardo Lunardi",
        "Stefano Civelli",
        "Kevin Roitero",
        "Gianluca Demartini"
      ],
      "abstract": "Large language models (LLMs) have been shown to encode information about the difficulty of the problems they process. However, it remains unclear whether these representations capture the difficulty of the underlying problem or are sensitive to how that problem is formulated. In this work, we investigate the robustness of difficulty representations in LLMs under meaning-preserving paraphrases. Using 3,975 mathematical questions from the AMC subset of the Easy2Hard benchmark, we generate ten paraphrases per problem and train linear probes on layer-wise representations from eight instruction-tuned LLMs to predict ground-truth difficulty. We evaluate probe generalization across original and paraphrased formulations of the same problems. Our results show that difficulty remains decodable across formulations but is not formulation-invariant, despite the underlying problem remaining unchanged. We further investigate this sensitivity through semantic and lexical similarity, accuracy, and controlled benchmark exposure through fine-tuning. These findings imply that difficulty estimates derived from canonical benchmark wording may not carry over to differently worded requests, so difficulty-aware evaluation should be tested across formulations.",
      "published": "2026-12-29T16:01:27Z",
      "abstract_url": "http://arxiv.org/abs/2612.46852v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46852v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Understanding and Predicting Majority Voting Scaling Dynamics: A Probabilistic Perspective",
      "authors": [
        "Yexiang Liu",
        "Jie Cao",
        "Zekun Li",
        "Zhi Fang",
        "Huaibo Huang",
        "Ran He"
      ],
      "abstract": "Test-time scaling has been widely used to improve reasoning in large language models (LLMs) and multimodal LLMs. Existing studies mostly focus on scaling paradigms, whereas the effect of scaling configurations remains underexplored. In this paper, we systematically investigate majority voting scaling across 20 models, 5 prompting strategies, and 6 sampling parameter settings on 9 text-only benchmarks and 4 multimodal tasks. Our experiments reveal two counterintuitive phenomena: (1) configurations favored at small sample budgets can become suboptimal at larger budgets, and (2) under a fixed configuration, voting accuracy can exhibit non-monotonic or declining trends as the number of samples increases. We characterize these phenomena as Majority Voting Scaling Dynamics and develop a unified probabilistic framework to explain them. By modeling voting through the configuration-induced answer distribution, we show how its modal structure determines the asymptotic ceiling and long-run scaling behavior. We further derive exact exponential convergence rates and prove that uniformly distributing probability mass among erroneous answers maximizes voting accuracy at every sample budget. These results explain why early leaders can be overtaken and how questions converging at different speeds produce the non-monotonic majority voting accuracy curve on the full dataset. Furthermore, we propose Dirichlet-Inferred Prediction (DirIP) to forecast voting performance at scale from a small pilot run. DirIP estimates the underlying answer distribution using a conjugate Dirichlet prior and evaluates voting accuracy via multinomial Monte Carlo simulation with exact tie averaging. Our method reduces the overall mean absolute error from 0.713 to 0.390 percentage points compared with the strongest baseline.",
      "published": "2026-12-29T15:33:28Z",
      "abstract_url": "http://arxiv.org/abs/2612.46804v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46804v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "AoG: Uncertainty-Guided Adaptive Reasoning over Knowledge Graphs",
      "authors": [
        "Jiujiu Chen",
        "Yazheng Liu",
        "Sihong Xie",
        "Hui Xiong"
      ],
      "abstract": "The strong reasoning capabilities of large language models (LLMs) enable LLM-based agents to solve complex reasoning tasks through interactions with external tools and knowledge base. These interactions incur token and latency costs, but their benefits vary across decisions. In knowledge graph reasoning under a limited action budget, uniform exploration effort can waste actions on clear relation choices while leaving ambiguous ones insufficiently inspected. Reusing execution feedback poses another challenge: agents must avoid repeating verified failures without excluding actions that may be valid in a changed context. To address these challenges, we introduce \\method, a training-free reasoning agent over knowledge graphs that couples on-demand evidence acquisition with retry-scoped exact traversal exclusions. It uses uncertainty to switch relation exploration policy and bounded graph inspection. Verified local failures are retained in the current retry state as exact traversal exclusions. The key is scoped to the current query and chain fingerprint and does not encode all semantic context fields. Evaluation across three KGQA benchmarks shows that \\method achieves a favorable balance of answer quality and inference cost when compared with training-free agents under the reported inference settings.",
      "published": "2026-12-29T15:24:14Z",
      "abstract_url": "http://arxiv.org/abs/2612.46789v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46789v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Step-Opt++: Evolutionary Data Synthesis and Solver-Verified Learning for LLM-Based Optimization Modeling",
      "authors": [
        "Junran Pan",
        "Yang Wu",
        "Yifan Zhang",
        "Yang Huang",
        "Ning Xu",
        "Jian Cheng"
      ],
      "abstract": "Large Language Models have been increasingly applied to automated optimization modeling in Operations Research. However, three challenges limit their reliability on complex tasks: 1) existing training corpora are dominated by structurally simple formulations and offer limited exposure to problems involving intricate logical couplings, mixed-integer variables, or nonlinear terms; 2) generated solver code frequently executes without error yet silently deviates from the intended specification, a class of semantic failures that standard execution-based validation cannot detect; and 3) reinforcement learning from solver feedback receives little positive signal on hard problems, for which a group of sampled solutions rarely contains a correct one. We propose Step-Opt++, a framework that addresses these issues by learning only from verified experience, at the level of both data generation and policy training. An Evolutionary Data Synthesis mechanism, governed by a meta-controller Planner, evolves a small seed pool into a structurally diverse corpus through targeted strategies that progressively introduce complex modeling elements. A Dual-Reflector then verifies both problem descriptions and solver implementations, filtering out instances that are executable yet semantically misaligned. On the resulting corpus, the model is warmed up by supervised fine-tuning and then refined with Self-Imitation GRPO, which locally repairs failed rollouts by resampling from execution-guided truncation points and imitates solver-verified fixes with difficulty-aware weights, distilling solutions discovered through local search and solver feedback into single-pass generation. Experiments on seven benchmarks show that Step-Opt++ built on Qwen3-8B attains an average accuracy of 81.76%, compared with 70.24% for the state-of-the-art specialized baseline.",
      "published": "2026-12-29T15:20:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.46786v1",
      "pdf_url": "https://arxiv.org/pdf/2612.46786v1",
      "categories": [
        "cs.AI"
      ]
    }
  ]
};
