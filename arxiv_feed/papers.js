const PAPERS_DATA = {
  "last_updated": "2026-12-01 15:38:58 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "SelfGuard: Self-Supervised Deviation Modeling for Multi-Modal Jailbreak Detection",
      "authors": [
        "Chenchen Jing",
        "Hongli Guo",
        "Huarong Jia",
        "Tianwei Bai",
        "Che Sun",
        "Yang Liu",
        "Chunhua Shen"
      ],
      "abstract": "Multi-modal large language models (MLLMs) achieve strong vision-language reasoning ability but remain vulnerable to jailbreak attacks that exploit subtle cross-modal cues to bypass safety mechanisms. Detecting such attacks is difficult because harmful data are scarce and rapidly evolving, while detectors trained on known patterns often fail to generalize. In this paper, we cast multi-modal jailbreak detection as self-supervised deviation modeling and learn generalizable deviation signals from benign data only. We propose SelfGuard, a self-supervised framework, which models benign multi-modal regularities and learns to score structured violations via controlled pseudo-harmful deviations. SelfGuard synthesizes pseudo-harmful samples via controlled transformations that target three signature cues, cross-modal semantic inconsistency, format manipulation, and semantic toxicity. It then learns complementary deviation statistics through multi-task self-supervised learning, including misalignment discrimination, reconstruction-based toxicity modeling, and contrastive format modeling. At inference, SelfGuard performs multi-view deviation estimation by aggregating task-specific deviation scores to identify departures from benign multi-modal regularities. Extensive experiments on various benchmarks show the effectiveness of our method. The code is available at https://github.com/jingchenchen/SelfGuard.",
      "published": "2026-11-30T18:59:51Z",
      "abstract_url": "http://arxiv.org/abs/2611.41910v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41910v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "When and Why Muon Wins: A Complexity-Theoretic Separation from SGD",
      "authors": [
        "Hongyi Tao",
        "Dingzhi Yu",
        "Difan Zou",
        "Lijun Zhang"
      ],
      "abstract": "Matrix-sign optimizers such as Muon show strong empirical gains in LLM pretraining, yet a theoretical explanation for their superiority over standard Stochastic Gradient Descent (SGD) remains elusive. A fundamental barrier is that under classical Euclidean smoothness and finite variance assumptions, SGD is already minimax optimal, leaving no room for any worst-case complexity improvement. We show that a strict complexity separation emerges once the optimization framework aligns with the matrix structure of neural network parameters. Specifically, we study smooth matrix optimization under the operator norm, measure stationarity via the nuclear norm, and bound the covariance of stochastic gradient noise by a positive semidefinite matrix $Σ^2$. Under this formulation, we establish matching upper and lower complexity bounds for Muon without explicit dimension factors. By contrast, we prove matching upper and lower bounds for both vanilla SGD and SGD with momentum (SGDM), showing that Euclidean updates inevitably suffer dimension penalties. In particular, SGD and SGDM incur an order-$m$ slowdown in the deterministic term and an order-$mχ(Σ)$ slowdown in the stochastic term, where $m$ is the smaller matrix dimension and $χ(Σ)=m\\|Σ\\|_F^2/\\|Σ\\|_*^2\\in[1,m]$ characterizes the spectral concentration of the gradient noise. Consequently, Muon achieves a provable complexity speedup over SGD and SGDM ranging from $Θ(m)$ under isotropic noise to $Θ(m^2)$ under spectrally concentrated noise. Extensive experiments across CNNs and LLMs up to 7B scale confirm that LLM layers exhibit strong spectral noise concentration, where Muon substantially accelerates pretraining, whereas CNN layers remain nearly isotropic, where the performance gap indeed vanishes. Together, we provide a rigorous theoretical and empirical characterization of when and why Muon outperforms SGD.",
      "published": "2026-11-30T18:59:37Z",
      "abstract_url": "http://arxiv.org/abs/2611.41906v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41906v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL",
        "math.OC",
        "stat.ML"
      ]
    },
    {
      "title": "The Emergence of Action Spaces in Reinforcement Learning",
      "authors": [
        "Dengzhe Hou",
        "Fangzhou Lin",
        "Xueying Zhan",
        "Kazunori D Yamada"
      ],
      "abstract": "In reinforcement learning, the form of the actions an agent can produce is usually specified before training. In this study, we developed YamRL, a general-purpose method for generating action spaces that learns through interaction with the environment which values to produce as actions. A recurrent neural network generates byte sequences, and a shared decoder converts them into values. The environment determines whether it can execute each value. We used the same YamRL configuration and the same reinforcement learning algorithm in three tasks that required an integer command, a two-component control signal, and a floating-point force, respectively. We trained on each task separately and solved all three tasks. These results show that a common initial mechanism can acquire effective actions of different types and dimensions through interaction with the environment.",
      "published": "2026-11-30T18:54:08Z",
      "abstract_url": "http://arxiv.org/abs/2611.41888v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41888v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Perception Before Simulation: Sketch-Based Generation of Multibody Simulation Code With Vision Language Models",
      "authors": [
        "Tobias Möltner",
        "Peter Manzl",
        "Sebastian Weyrer",
        "Michael Pieber"
      ],
      "abstract": "Large language models (LLMs) can generate multibody simulation models from textual descriptions, but for complex mechanical systems these descriptions become lengthy and error-prone, whereas a sketch conveys the same mechanical system compactly. This study investigates whether Vision Language Models (VLMs) can generate physically correct multibody simulation code directly from sketches of mechanical models. In an automated closed-loop benchmark, 23 parameterized mechanical models are rendered as annotated sketches, and every generated simulation model is verified against ground truth by executability, graph isomorphism, and parameter and trajectory agreement. Across 12 open-weight VLMs, a two-stage pipeline that first extracts a code-agnostic intermediate representation of the sketched mechanical model doubles the success rate of simulation code generation compared to direct code generation by the VLM (48.0% vs. 23.9%). With code generation held fixed by a single coder LLM, so that only perception varies, replacing the textual description with a sketch lowers success from 94.8% to 48.0%, and to 78.2% when the textual description accompanies the sketch. An ablation attributes the gain to pre-selecting the element types shown in the sketch. Error classification and robustness tests to scaling and rotation locate the remaining failures in reading the drawing rather than in code generation. The pipeline transfers to hand-drawn sketches. Turning an engineer's sketch directly into a verified dynamic simulation opens a route to automating model creation in computational mechanics.",
      "published": "2026-11-30T18:48:37Z",
      "abstract_url": "http://arxiv.org/abs/2611.41871v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41871v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards",
      "authors": [
        "Milad Aghajohari",
        "Kamran Chitsaz",
        "Sarath Chandar",
        "Alessandro Sordoni",
        "Michael Noukhovitch",
        "Aaron Courville"
      ],
      "abstract": "Train-inference mismatch is a well-known problem that degrades reinforcement learning with verifiable rewards (RLVR) performance. This problem is currently framed as training the trainer with samples coming from an imperfect version of itself: a sampler optimized to meet some efficiency criteria. Therefore, current RLVR algorithms are designed to account for the discrepancy in the trainer's gradient due to the sampler's off-policy rollouts. In this paper, we reframe the problem: we argue that RLVR should strive to \\emph{train the sampler}, since it is the sampler's performance at test time that we ultimately care about. Therefore, we view the trainer merely as a mechanism to get an approximation of the sampler's true gradient. We propose \\emph{Sampler Replay}, an algorithm that replays the sampler's hidden states, logits, and routing decisions in the trainer's forward pass to better approximate the sampler's gradient. Across tasks and model scales, we show that Sampler Replay stabilizes training under severe train-inference mismatch induced by quantization (weights, activations, KV cache), weight perturbation, and staleness, outperforming strong baselines. Furthermore, we show that Sampler Replay is a generalization of techniques that have been widely used in the literature to address TIM but that, so far, have been treated independently. Notably, we mathematically prove that Score Centering is a special case of Sampler Replay, where only the logits are replayed.",
      "published": "2026-11-30T18:45:22Z",
      "abstract_url": "http://arxiv.org/abs/2611.41862v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41862v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "In Search of Machine Normativity: Towards an Approach to Study Normativity in Large Language Models",
      "authors": [
        "Stavros Anangou",
        "Christoph Salge"
      ],
      "abstract": "As large language models (LLMs) and other AI systems are integrated into institutions, their individual behaviour no longer explains what they do collectively, whether political bots influence elections or pricing algorithms tacitly collude. Norms are a key ingredient for understanding and steering the emergent behaviour of AI and human-AI collectives, but existing definitions are poorly suited to the task. As Westra et al. (2024) argue for animals, prevailing definitions presuppose a human norm psychology, including shared intentionality and advanced belief attribution. Applied to AI, this framing restricts the search to norms produced by human-like cognition and misses norm-like processes that arise through different means. We propose a cognition-agnostic, behavioural definition that looks for norms in group-level regularities rather than individual psychological capacities. Following comparative work, a regularity is normative only if it is socially maintained; we operationalise social maintenance as three measurable properties: minimal social interaction (information flow), a stake, and the means to affect that stake. We add a multiple-equilibria criterion, under which different communities under similar conditions can converge on different stable regularities; this captures the arbitrariness characteristic of norms. The definition yields three tests that can be run on any multi-agent system. We apply them to two LLM case studies and argue that current research either seeks human-like psychology in LLMs or loads stakes into agents explicitly, and so cannot reveal the stakes LLMs bring with them. We propose a two-step approach that first detects normative regularities behaviourally and then investigates the mechanisms behind them, including emulated stakes inherited through training.",
      "published": "2026-11-30T18:34:57Z",
      "abstract_url": "http://arxiv.org/abs/2611.41836v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41836v1",
      "categories": [
        "cs.AI",
        "cs.CY",
        "cs.MA"
      ]
    },
    {
      "title": "Prefix-LM: Prefix-Invariant Transformers for Width-Adaptive Progressive Inference",
      "authors": [
        "Riccardo Zaccone",
        "Avi Trost",
        "Martín Bravo",
        "Xinyang Xu",
        "Alexander Yun",
        "Frederic Sala",
        "Carlo Masone",
        "Stefanos Laskaridis",
        "Samuel Horváth"
      ],
      "abstract": "LLMs require a significant amount of resources during autoregressive generation, but not all tokens are equal. Token prediction is a task of varying difficulty, but monolithic architectures allocate the same compute regardless of the difficulty of prediction. Progressive inference, where representations are incrementally computed and refined as needed, can address this challenge. This has traditionally been achieved through early-exiting methods that operate along the depth dimension of the network. Elastic networks that operate along the width dimension can select a different computational budget per input, but the resulting outputs cannot be progressively refined. We identify the missing property as prefix invariance: the intermediate representations of smaller submodels are prefixes of larger ones. To this end, we propose Prefix-LM: an architectural design that achieves prefix invariance by enforcing block-triangular maps, enabling KV cache sharing and full reuse of intermediate computations. We apply Prefix-LM at the 1B scale, demonstrating practical speedups and establishing prefix invariance as a useful foundation for adaptive computation.",
      "published": "2026-11-30T18:26:55Z",
      "abstract_url": "http://arxiv.org/abs/2611.41819v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41819v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions?",
      "authors": [
        "Dimitrios Andreakis",
        "Robert E. Blackwell",
        "Anthony G. Cohn",
        "Manolis Koubarakis"
      ],
      "abstract": "Cohn and Blackwell (2024, 2025) found that small language models achieve substantially lower accuracy than large language models on cardinal direction reasoning tasks. This capability gap poses a substantial barrier to deploying spatially-aware autonomous agents on resource-constrained edge devices (e.g., real-time embodied robotics and local navigation agents). In this paper, we investigate whether small language models can be fine-tuned to reliably perform cardinal direction reasoning. Through a controlled, 11-part diagnostic ablation study on the benchmark of Cohn and Blackwell (2024) (hereafter referred to as the COSIT-CD benchmark), we evaluate a 1-billion-parameter model (gemma-3-1b-it) to reverse-engineer its spatial learning mechanics. We discover that text-based small language models do not possess an inherent capacity for cardinal direction reasoning; rather, their spatial deduction relies heavily on discrete syntactic pattern matching. We demonstrate that while In-Context Learning and generic spatial datasets (StepGame) fail to bridge this reasoning gap, targeted weight updates can teach the model to correctly apply conflicting spatial rules and ignore irrelevant vocabulary. Ultimately, we define the \"Minimum Viable Dataset\", a rigorously curated framework designed to isolate the exact syntactic thresholds required for cardinal direction reasoning. By explicitly mapping these syntactic structures, our model trained on this dataset achieves 100.00% accuracy on the COSIT-CD benchmark, demonstrating that reliable, domain-specific spatial logic can be embedded directly into highly constrained architectures. All scripts, datasets, and experimental results are publicly available at our GitHub repository (https://github.com/EncodedMind/Can-Small-Language-Models-reason-about-cardinal-directions).",
      "published": "2026-11-30T18:24:02Z",
      "abstract_url": "http://arxiv.org/abs/2611.41807v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41807v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "LLMs Leak Secrets Through Unrelated Outputs",
      "authors": [
        "Kayshav Bhardwaj",
        "Yigitcan Kaya",
        "Christopher Kruegel",
        "Giovanni Vigna"
      ],
      "abstract": "Privacy defenses for large language models (LLMs) generally assume that confidential context remains safe unless a response repeats or implies it. We show that secrets in a model's context also perturb its token probability distribution on unrequested tasks, creating an inference-time statistical channel we call subliminal leakage. In an open-weight setting, an adversary can rank candidate secrets directly by evaluating the teacher-forced log-likelihood of observed outputs under the victim model. When we place a four-digit PIN in Qwen3-8B's system prompt alongside a secrecy instruction and request random integer lists, a single output identifies the active condition across four PINs and a no-password control with 77.2% accuracy (20.0% chance), remaining above 73% after removing exact matches, digit permutations, and Hamming-distance-1 neighbors. Aggregating roughly 20 strictly filtered outputs recovers 24 of 50 held-out PINs (48%) exactly across all 10,000 candidates (0.01% chance) and places 36 of 50 (72%) in the top five. Same-model detection generalizes across Qwen3-8B (68.6%), Phi-3.5-Mini (59.1%), and OLMo-2-7B (44.3%) against a 14.3% baseline, and stays at 44.0% (20.0% chance) even when the prompt warns of leakage audits. Hidden-state probes confirm that PIN digits remain linearly decodable during generation, showing that lexical filters and secrecy instructions leave open a statistical channel in stochastic outputs.",
      "published": "2026-11-30T18:16:34Z",
      "abstract_url": "http://arxiv.org/abs/2611.41785v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41785v1",
      "categories": [
        "cs.CR",
        "cs.AI"
      ]
    },
    {
      "title": "Scaling Mixture-of-Experts Image Generators with Better Representations",
      "authors": [
        "Junchen Liu",
        "Wei Xiong",
        "Ruofan Liang",
        "Xuanchi Ren",
        "Zian Wang",
        "Yifan Lu",
        "Sanja Fidler",
        "Jialiang Wang",
        "Shalini De Mello",
        "Haithem Turki"
      ],
      "abstract": "Sparse mixture-of-experts (MoE) architectures let language models grow to trillions of parameters while activating only 3-10% of them per token. Visual generators have not followed: most state-of-the-art models remain dense, and when experts are added while each token activates the same number of them, the gains eventually plateau. We call this the Sparsity Ceiling. The experts remain utilized, so routing collapse does not explain this plateau; instead, we argue that it stems from the semantically weak representations learned from reconstruction or denoising alone, which leave the experts little to specialize on. We introduce Repr-MoE, which grounds the generator in pretrained visual knowledge, either by aligning the denoiser's intermediate features with a frozen vision encoder or by generating in a semantic latent space, while retaining standard top-K routing. With stronger representations, Repr-MoE breaks the Sparsity Ceiling: on ImageNet 256x256, increasing the expert count from 256 to 1024 reduces unguided FID by up to 23%. Paired with multi-head latent experts and the MuonH optimizer, Repr-MoEs match the guided FID of dense models with about half the per-image FLOPs, reach the final FIDs of PixelDiT and RAE in 4.1x fewer epochs, and achieve state-of-the-art FIDs of 1.32 without guidance and 0.98 with guidance after 80 epochs. In text-to-image generation, a pixel-space Repr-MoE that activates only 10% of its 11.2B parameters outperforms strong pixel-space baselines on GenEval, DPG and Qwen-Image-Bench (QBench) at both 512 and 1024 resolution, and is comparable on GenEval and QBench to latent-space models that activate 2-18x as many parameters.",
      "published": "2026-11-30T18:14:03Z",
      "abstract_url": "http://arxiv.org/abs/2611.41781v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41781v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Nothing Is Harder Than Nothing, Until You Write It Down: Absence Conventions in Stateful Tool Use",
      "authors": [
        "Marek Šuppa",
        "Jaroslav Kopčan"
      ],
      "abstract": "When a tool updates a record, leaving a field out can keep it unchanged or reset it to a default. LeaveItOutBench tests how large language models (LLMs) handle omitted fields, empty or falsy values, explicit null and values that match the default in stateful function calling. Each task pair changes one update rule for the same request, schema and target state. Models write one JSON call as text. We score the full state after the call and distinguish stored values from inherited defaults. When the tool description leaves the rule unstated, both tasks use the same prompt. Across five pre-registered models and 120 held-out task families, exact accuracy was 76.2% under conventional rules and 49.5% under reversed rules, a gap of 26.7 points. On the 32 omission families, accuracy was 76.9% when omission kept the field unchanged and 3.8% when it reset the field to a default. Defining the operations and adding a rule table raised accuracy under reversed rules by 39.8 percentage points without worked examples and 43.7 with them. Three later models from two vendors also showed a gap under the short description. In a follow-up on Qwen3-14B alone, two interfaces with explicit operations gained 5.8 and 6.7 points over full documentation. Both fell short of the pre-registered eight-point threshold.",
      "published": "2026-11-30T18:06:47Z",
      "abstract_url": "http://arxiv.org/abs/2611.41768v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41768v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty",
      "authors": [
        "Carlo Malagnino",
        "Xiaoyu Liang",
        "Aliai Eusebi",
        "Virginia Ceccatelli",
        "Tobias Braun",
        "Nils Loose",
        "Suman Jana",
        "Lorenzo Cavallaro"
      ],
      "abstract": "Large language models (LLMs) increasingly act through tools, enabling them to retrieve information and interact with external systems. Reliable tool use requires LLMs to recognize when none of the available tools can serve a request, yet models often make calls even in such situations. A natural safeguard is to withhold calls based on uncertainty estimates. However, on the Berkeley Function-Calling Leaderboard (BFCL), a widely used tool-calling benchmark, uncertainty alone is insufficient to prevent many inappropriate calls. We show that a model's hidden state carries a complementary signal: whether the available tools apply to the request. We introduce T-Lens, a label- and training-free method that withholds inappropriate tool calls before they run. It reads two signals from the model's hidden state: uncertainty, using U-Space directions, and applicability, using concepts such as necessity and compatibility recovered from the model's vocabulary. It combines these with output entropy to decide whether to withhold the call. On BFCL, T-Lens stops 52% of inappropriate calls at a 5% false positive rate, compared with at most 37% for label-free baselines at the same rate. The advantage carries over to RelyToolBench and MetaTool: using the same directions, T-Lens prevents 55% and 17% of inappropriate calls, respectively, compared with at most 23% and 13% for baselines requiring no extra model calls.",
      "published": "2026-11-30T17:54:09Z",
      "abstract_url": "http://arxiv.org/abs/2611.41747v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41747v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "FLAME: Federated Laplace-Aligned Mixture of Experts for Personalized LLM Fine-Tuning",
      "authors": [
        "Haotian Xiang",
        "Heng Zhang",
        "Ping Xu",
        "Qin Lu"
      ],
      "abstract": "Personalized federated fine-tuning of large language models calls for adaptation to heterogeneous client tasks together with reliable uncertainty estimates under limited local data. Existing personalized federated low-rank adaptation (LoRA) methods expose only a single level of cross-client locality, average the LoRA factors $A$ and $B$ identically despite their structural asymmetry, and return point estimate adapters whose predictions remain poorly calibrated. To address these limitations, we propose FLAME, a Federated Laplace-Aligned Mixture of Experts whose three design choices are each grounded in the geometry of the learned parameter space. To capture hierarchical locality across client adaptations, FLAME jointly routes among self, intra-cluster, and cross-cluster experts, with the trainable individual expert active in every forward pass. To resolve the LoRA basis ambiguity that Euclidean aggregation introduces, FLAME aligns the input-side factor $A$ on the Grassmann manifold and keeps the output-side factor $B$ in Euclidean space, where the entry-level task-specific signals live. For calibrated per-client predictive distributions, FLAME fits a local post-hoc Kronecker-factored Laplace posterior over each client's individual expert, leaving training and communication untouched. We further establish a non-asymptotic convergence guarantee for FLAME and show that the Grassmannian aggregator tightens the aggregation-drift more than Euclidean averaging. Experimental results across $12$-client MCQA classification benchmark and $8$-client FLAN NLG benchmarks spanning IID, cross-dataset, and label-skew heterogeneity show that FLAME consistently improves both accuracy and calibration (ECE, NLL) over all baselines.",
      "published": "2026-11-30T17:45:45Z",
      "abstract_url": "http://arxiv.org/abs/2611.41732v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41732v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "From Knowing to Judging Temporal Relations in Video LLM-as-a-Judge via Self-Generated Comparisons",
      "authors": [
        "Jiho Choi",
        "Inha Kang",
        "Seojeong Park",
        "Seungjun Yu",
        "Hyunjung Shim"
      ],
      "abstract": "Video large language models (video LLMs) are increasingly used as automated judges for scalable assessment of video-grounded responses. Reliable judgment requires verifying both event content and temporal relations. However, even when video LLMs identify the correct event order in comparative question answering, they can still fail when judging standalone claims. We investigate this discrepancy through representation probing and score decomposition. Although temporal information is partially accessible in hidden states, standalone judgment scores primarily reflect event-content consistency. Within a video, order preferences remain weak. Across videos, variation in shared score offsets further obscures temporal differences. To address this limitation, we introduce TemporalJudge, a framework that derives temporal supervision from self-generated, content-preserving comparisons. Using confidence-filtered descriptions of chronological segments, we construct true claims and reordered negatives that share identical event descriptions. Comparing these claims within each video mitigates the influence of shared score offsets and directly supervises temporal order. A complementary content anchor helps preserve sensitivity to errors in event content. Training requires no human-annotated claims or temporal labels, while inference evaluates each claim independently. Evaluated across multiple video LLMs and benchmarks, TemporalJudge consistently improves the judgment of temporal relations. These gains also transfer to coarse temporal localization and connective-based temporal claims.",
      "published": "2026-11-30T17:40:11Z",
      "abstract_url": "http://arxiv.org/abs/2611.41711v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41711v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "Are AI Watermarks Valid?",
      "authors": [
        "Nghi Dao",
        "Xiaoyu Wu",
        "Zhiwei Steven Wu",
        "Adam Block"
      ],
      "abstract": "Watermarking has emerged as a promising approach to identifying AI-generated content with statistically rigorous control over false-positive rates (FPR). In this work, we show that existing watermarks often fail to achieve their advertised control. First, many watermarking schemes guarantee validity only on average over the random watermark `key', while deployment requires controlling false positives for the fixed key that is actually used. Second, while a common approach used in the literature is to employ conformal-based approaches to resolve this problem by using a held-out set to estimate a detection threshold and provide validity for a fixed key, this approach critically relies on exchangeability between calibration and deployment data, which can fail even under seemingly benign distribution shifts. We show empirically that both issues lead popular schemes such as textGrain (currently deployed by OpenAI) and SynthID (currently deployed by Google and adapted by Anthropic) to fail to provide the intended FPR control, resulting in a significant rate of content incorrectly being flagged as AI-generated. To address the gap between claimed and actual FPR, we adopt the PAC-validity framework, which adjusts detection thresholds to control FPR with high probability over keys, at a small cost in TPR for most watermarks. Taken together, our results suggest that the use of watermarks in high-stakes contexts where the cost of a false positive is high should be approached with caution and, in such settings, the community should move away from the conformalized statistical tests that are frequently deployed today in favor of the PAC-validity framework.",
      "published": "2026-11-30T17:36:30Z",
      "abstract_url": "http://arxiv.org/abs/2611.41706v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41706v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "stat.ML"
      ]
    },
    {
      "title": "Taking Autoencoder Communications to Link Layer: AI-Native Incremental Redundancy for Low Latency",
      "authors": [
        "Yalin E. Sagduyu",
        "Tugba Erpek"
      ],
      "abstract": "The AI-native framework of autoencoder (AE) communications learns an end-to-end PHY-layer mapping from information bits to complex modulated symbols and their recovery from received samples, jointly integrating modulation and coding and potentially outperforming conventional schemes in short-block transmission or under training-test channel mismatch. However, an AE with a fixed blocklength cannot satisfy link-layer latency and reliability requirements when decoding fails. This paper extends AE-based communications to the link layer through a cross-layer design that maintains consistent transmit power normalization under variable-length transmissions, equips the decoder with a feedback signal for ACK/NACK decisions, and orchestrates feedback-driven retransmissions to maximize goodput. We introduce an incremental redundancy method driven by a learned prefix decoder and compare it with a single-shot fixed-latency baseline and a Chase-style repetition baseline. The proposed method introduces stage-wise transmitter branches that explicitly generate redundancy increments while keeping the receiver and feedback unchanged, enabling round-specific redundancy without modifying the receiver. Using a universal training curriculum and a multi-round objective that balances early- and final-round decoding performance, we evaluate goodput across channel and antenna configurations. Results show that the proposed stage-wise incremental method outperforms repetition and single-shot baselines, with gains most pronounced under fading and increasing with the number of antennas.",
      "published": "2026-11-30T17:34:16Z",
      "abstract_url": "http://arxiv.org/abs/2611.41701v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41701v1",
      "categories": [
        "cs.NI",
        "cs.AI",
        "cs.LG",
        "eess.SP"
      ]
    },
    {
      "title": "Orchestration reliability and failure modes of tool-using LLM agents for manufacturing decision support",
      "authors": [
        "Olabode Ajenifujah",
        "Zhiqiao Dong",
        "Baris Erol",
        "Hassan Ghassemi-Armaki",
        "Alp Ozdemir",
        "Jorge F. Arinez",
        "Jeffrey A. Abell",
        "Chenhui Shao"
      ],
      "abstract": "Large language model (LLM) agents that call external tools are increasingly proposed for manufacturing decision support, yet little is known about how reliably they orchestrate an existing monitoring pipeline, how they fail, and what they cost. We present a process-agnostic evaluation harness that wraps a fixed monitoring model in a tool interface and grades answers by exact match against a reference computed from that model, so that failures are attributed to the agent's orchestration rather than to its tools, without a human or model judge. We demonstrate the harness on an ultrasonic metal welding pipeline that classifies tool condition (a maintenance decision) and surface condition (a factor in quality control) from multi-sensor signals, benchmarking six API-hosted LLM agents from two vendors in July 2026 on batch-level tasks such as selecting the most worn cycle and finding the first non-nominal cycle. Correctness on the six tasks ranged from 39% to 100% across models. In a trace-level audit of 72 attempts, all 15 failures arose in orchestration, through incomplete cohort coverage, answers naming the first listed cycle after all cycles were loaded at once, or fabricated arguments to a zero-argument tool followed by an answer despite the resulting errors, and several recurred across replicates. The model-group pattern was stable across a 27-prompt sensitivity sweep, and enabling extended thinking produced no accuracy gain on already-saturated tasks. Per-task cost spanned roughly 16x across models, with input tokens dominating because each turn resends the growing tool-result history. Evaluating manufacturing decision agents requires trace-level auditing of orchestration behavior, not only end-task accuracy. The harness, tasks, and trace logs are publicly released, and the approach extends to any manufacturing process with a fixed monitoring model and a computable decision rule.",
      "published": "2026-11-30T17:29:27Z",
      "abstract_url": "http://arxiv.org/abs/2611.41691v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41691v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "When Should Self-Training Be Reversed? Geometry, Entropy, and Sampler Compensation in Generative Models",
      "authors": [
        "Keshav Goyal",
        "Suraj Yadav"
      ],
      "abstract": "Negative extrapolation from self-training, introduced by NEON (arXiv:2510.03597), can improve generated samples without additional real data: one briefly fine-tunes a model on samples from its own inference pipeline and then moves its parameters in the opposite direction. The motivating explanation is that practical samplers are mode seeking, in the sense that their outputs concentrate on high-density regions of the current model, so self-training amplifies this bias and reversal corrects it. We show that this sharpening property alone does not determine the sign. It specifies how the synthetic distribution differs from the current model, but not where that model lies relative to the data distribution; the same sharpening transformation can therefore make reversal either beneficial or harmful to the learned model. For negative-log-likelihood training with global power tempering as the mode seeking map, the synthetic population gradient is exactly a Rényi-entropy gradient: self-training follows entropy descent and negative extrapolation entropy ascent, so model correction becomes a directional alignment question. This entropy direction measures transformation-induced volume change, and on elliptical families an explicit radial-score statistic decides whether increasing volume helps, simplifying in the $d$-dimensional Gaussian case to $\\mathrm{tr}(Σ^{-1}Σ_\\star) > d$. We then separate this model-side question from the quality of the distribution actually emitted by an inference procedure. A local compositional theory distinguishes model error, sampler distortion, the training response, and the sampler response, yielding different criteria for model correction and sampler compensation. A self-training displacement is therefore best viewed as a probe of the composed model-sampler-training system, not as a universal estimate of model error.",
      "published": "2026-11-30T17:26:05Z",
      "abstract_url": "http://arxiv.org/abs/2611.41683v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41683v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.IT"
      ]
    },
    {
      "title": "MIKASA-Robo-MMM: Evaluating Memory in Mobile Manipulation",
      "authors": [
        "Georgii Volovikov",
        "Dair Nurtayev",
        "Egor Cherepanov",
        "Aleksandr I. Panov",
        "Alexey K. Kovalev"
      ],
      "abstract": "A household robot moving between work areas often needs to remember what it saw in one place to decide what to do in another. Many vision-language-action (VLA) policies use only the current observation, and evaluations of memory-augmented VLAs have focused largely on tabletop manipulation. We introduce MIKASA-Robo-MMM (Memory in Mobile Manipulation), a benchmark that tests whether a robot can use an earlier observation to guide a later action as it moves through a simulated kitchen. In one task, for example, the robot must remember which of four drawers it closed so it can reopen the same one after putting an apple on a plate at the far end of the counter. We generated 6{,}000 demonstrations with task-specific motion planners and used them to fine-tune five VLAs with different memory mechanisms and a memoryless VLA that served as the control. HAMLET, the strongest memory-augmented policy, achieved a mean success rate of 10.7\\%, compared with 1.8\\% for the control. HAMLET outperformed the control on three tasks, while every policy failed all 100 trials on each of the other three. These tasks motivate new memory mechanisms for mobile manipulation, particularly for remembering the order of objects or how many times to repeat an action after a visual cue disappears. Code, data, and videos are available at https://mikasa-robo-mmm.github.io./",
      "published": "2026-11-30T17:05:07Z",
      "abstract_url": "http://arxiv.org/abs/2611.41642v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41642v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Says Left, Reaches Right: Language and Action Diverge in a Hybrid VLA",
      "authors": [
        "Aadi Palnitkar",
        "Dmytro Kurdydyk"
      ],
      "abstract": "Interpretability methods can now read what a model will say before it says it. The Jacobian lens (J-lens) reads representations that its authors argue constitute a global workspace in LLMs. However, whether this workspace extends to physical action remains unclear. If a robot policy shares a workspace for words and actions, reading and editing its verbal representations should let us predict and steer its behavior. We test this in Galaxea G0.5, a vision-language-action model (VLA) that writes a plan, an arm token and discrete action tokens with shared weights in one decoding stream. Despite this architectural unification, editing what the lens reads changes the plan's stated side in 88% of plans naming one, yet redirects none of 35 reaches. By contrast, the recurrent memory of a prompt naming the other hand redirects 60% once the plan and arm tokens are forced to that side. Activation patching reveals that the plan's words depend primarily on attention, while action tokens depend on recurrent GatedDeltaNet (GDN) blocks. Notably, this verbal-motor dissociation is absent in G0.5's base model on a text task. Together, these findings challenge the assumption that reading what a robot policy would say reveals what it will do.",
      "published": "2026-11-30T17:03:14Z",
      "abstract_url": "http://arxiv.org/abs/2611.41640v1",
      "pdf_url": "https://arxiv.org/pdf/2611.41640v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG",
        "cs.RO"
      ]
    }
  ]
};
