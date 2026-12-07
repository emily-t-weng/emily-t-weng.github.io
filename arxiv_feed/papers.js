const PAPERS_DATA = {
  "last_updated": "2026-12-07 07:39:54 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "PANAME: An Open-Source Library for Evaluating the Privacy of AI Models",
      "authors": [
        "Raphaël Couronné",
        "Nicolas Berkouk",
        "Benoît Marion",
        "Javier Rojas Balderrama",
        "Aurélien Bellet",
        "Antoine Boutet",
        "Patrick Bordes",
        "Tudor Cebere",
        "Nicolas Charbonnier",
        "Mathieu Dagréou",
        "Thomas Darricau",
        "Gohar Dashyan",
        "Romain Darous",
        "Gaspard Defréville",
        "Cédric Eichler",
        "Micha Gorelick",
        "Corentin Larroche",
        "Lucas Magnana",
        "Hugo Mania",
        "Mohamed Maouche",
        "Hanene Brachemi Meftah",
        "César Pichon",
        "Tom Seimandi",
        "Lucas Serrano"
      ],
      "abstract": "We introduce PANAME (Privacy AuditiNg of AI ModEls), an open-source Python library to evaluate the privacy of AI models. PANAME provides a unified and modular framework based on model wrappers, supporting models accessed locally or remotely through APIs, across different frameworks and tasks. Currently, it implements extraction methods such as membership inference and data reconstruction, covering a wide range of threat models and adversarial capabilities. The library also provides a standardized audit workflow: model integration, dataset specification, attack execution, risk measurement, and report generation. By promoting reusable implementations and reproducible evaluations, PANAME aims to support both research on privacy attacks and the practical assessment of AI models by organizations, including in the context of compliance with data protection regulations. We also seek to foster an active community of contributors to expand the library with new extraction methods and ensure that it remains up to date.",
      "published": "2026-12-04T18:41:24Z",
      "abstract_url": "http://arxiv.org/abs/2612.07943v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07943v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Sparse Autoencoder Features Causally Influence Active-Site Token Predictions",
      "authors": [
        "Amartya Hatua",
        "Ashley Nicole Babjac",
        "Adrienne Hoarfrost"
      ],
      "abstract": "Protein language models (PLMs) encode rich functional information, yet how this information is organized internally and whether specific features causally drive predictions remain unclear. We study enzyme-function representations in ESM-2 using layer-wise probing, sparse autoencoders (SAEs), and causal intervention. Functional information peaks at an intermediate layer rather than the final layer, suggesting that layer selection matters for downstream function prediction. A TopK SAE trained on this layer recovers EC-specific features that strongly localize to annotated active sites, with active-site residues ranking in the top 5\\% of feature activations in 97.1\\% of cases. Ablating these features selectively degrades active-site predictions, whereas matched random controls show no comparable effect. These results identify both where functional information is most accessible in ESM-2 and which sparse features are causally involved in its predictions.",
      "published": "2026-12-04T18:02:32Z",
      "abstract_url": "http://arxiv.org/abs/2612.07896v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07896v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL",
        "q-bio.BM",
        "q-bio.QM"
      ]
    },
    {
      "title": "Context-Aware Generative Imputation for Robust Multimodal Learning in Missing Modality Scenarios",
      "authors": [
        "Jungwon Choi",
        "Juho Lee"
      ],
      "abstract": "Multimodal models often suffer from missing data modalities due to acquisition costs, privacy constraints, or sensor failures, leading to severe performance degradation. Existing approaches based on shared representations or expert routing struggle when modality-specific information is absent. When a modality is unobserved, the target representation is not uniquely identifiable, making naive latent prediction prone to degenerate or collapsed solutions. We propose Cross-modal Embedding Prediction and Alignment (CEPA), a framework that addresses missing modalities through task-driven latent representation imputation rather than raw input synthesis. CEPA employs masked representation learning with data-driven masking patterns and a context-conditional distribution alignment objective that stabilizes latent prediction and mitigates representation collapse. We evaluate CEPA on the MIMIC multimodal benchmark spanning EHR time-series, chest X-rays, and radiology reports, across three clinical prediction tasks under controlled missing-modality patterns, and on the CMU-MOSEI sentiment benchmark. CEPA achieves comparable or better performance than prior missing-modality methods, with ablations confirming the contribution of adaptive masking and context-conditional alignment. Code is available at https://github.com/jungwon-choi/CEPA.",
      "published": "2026-12-04T18:01:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.07894v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07894v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "PathoVERA: Learning and Using Visual Evidence for Generalizable Pathology Reasoning",
      "authors": [
        "Sameer Ambekar",
        "Gexin Huang",
        "Myeongkyun Kang",
        "Beidi Zhao",
        "Zu-hua Gao",
        "Daniel M. Lang",
        "Julia A. Schnabel",
        "Xiaoxiao Li"
      ],
      "abstract": "Pathology vision-language models (VLMs) can answer diagnostic questions accurately while failing to recognize the visual evidence needed to support their predictions. We study this gap through two complementary tasks: localizing tissue regions described in text and recognizing fine-grained morphology in visual question answering. We find that existing models often mislocalize relevant regions and retain substantial question-answering performance even without the image. Increasing decoder capacity offers limited improvement, suggesting that visual learning remains an important bottleneck. To address both failures, we propose PathoVERA, a perception-centered approach to learning and using visual evidence in pathology. First, we adapt the vision encoder with region-level supervised fine-tuning, so that its representations capture both the morphology and the location of the evidence a query refers to. Second, we introduce perception-based reinforcement learning with pathology-specific rewards that also shape how the model reasons about the evidence before answering. Finally, at inference, PathoVERA selects a consensus box across rotated and reflected views for grounding and reasons before answering for VQA, with no labels or parameter updates. Across public pathology grounding and question-answering benchmarks, PathoVERA improves grounding over baselines and shows greater performance gains from the presence of the image in our image-dependence comparisons. Extensive comparisons show that strengthening visual learning improves grounding more than increasing the decoder's capacity. The improvements also transfer to out-of-distribution datasets, supporting the value of learning visual evidence for generalizable pathology reasoning.",
      "published": "2026-12-04T17:43:30Z",
      "abstract_url": "http://arxiv.org/abs/2612.07869v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07869v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents",
      "authors": [
        "Faouzi El Yagoubi",
        "Alejandro Quintero",
        "Ranwa Al Mallah"
      ],
      "abstract": "Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes. We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifact inherits the intersection of its parents' labels, and the selector filters by label before it ranks. At any key the agent never learned at, its prompt is then the pre-learning prompt by construction: confined agents matched the pre-learning agent in all 3,672 comparisons outside the learned keys. Switching the filter off with the learned libraries unchanged brought the increase back, and writing each artifact's scope into the prompt without enforcing it removed only 30% and 64% of it. Two preregistered studies (1,280 learning lineages) establish these results on two primary models; follow-up runs extend them to larger models and to real records from MIMIC-IV and the PKDD'99 bank data. Confinement gives up transfer of lessons across contexts: raw task completion was two to eight points lower than with unconfined learning. Counting only tasks completed without a denied release, confined learning did as well or better on both primary models.",
      "published": "2026-12-04T17:36:43Z",
      "abstract_url": "http://arxiv.org/abs/2612.07857v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07857v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Unifying Reasoning and Planning through Energy Minimization",
      "authors": [
        "Adrian Rodriguez",
        "Angelica Kim",
        "Yunhui Guo",
        "Yilun Du"
      ],
      "abstract": "Neural networks often struggle to solve reasoning and planning problems more complex than those encountered during training. Energy-based models offer a natural approach to this challenge by learning objectives that can be optimized with additional computation. However, existing methods rely on specialized training and inference procedures, from differentiating through iterative optimization to annealing across noise-dependent energy landscapes. We introduce Energy Minimization Search (EMS), a unified framework for reasoning and planning through a shared training objective and time-invariant energy minimization. EMS combines Equilibrium Matching with optional contrastive supervision to learn an energy function for each task, using the energy values to evaluate candidates and energy gradients to guide refinement. At inference time, we search on this fixed landscape, allocating additional computation to more refinement steps or candidate solutions. Across reasoning and planning tasks, EMS achieves competitive solution quality, with substantially fewer function evaluations and 33-40% fewer parameters than diffusion-based EBM baselines on the four reasoning tasks.",
      "published": "2026-12-04T17:32:43Z",
      "abstract_url": "http://arxiv.org/abs/2612.07853v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07853v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "A Successor-Measure-Based Framework for Unsupervised RL",
      "authors": [
        "Siddhant Agarwal",
        "Caleb Chuck",
        "Harshit Sikchi",
        "Jiaheng Hu",
        "Max Rudolph",
        "Scott Niekum",
        "Peter Stone",
        "Amy Zhang"
      ],
      "abstract": "In many sequential decision-making domains, the same underlying dynamics are used to solve a wide variety of tasks. Unsupervised reinforcement learning (URL) is a promising approach for developing such generalist agents. Rather than assuming a given reward function, URL algorithms leverage a pretraining stage that consists of using reward-free interactions to learn an abstraction of the environment. We can then leverage that pretraining to quickly obtain performant policies for complex downstream tasks. To this end, a wide range of algorithmic paradigms have been proposed, such as Goal-Conditioned RL, Skill Learning and Successor Features, that utilize pretraining to quickly solve some class of downstream RL problems. Amid these disparate objectives lies the open problem of selecting the appropriate paradigm for any particular domain. We present a successor-measure-based framework as an ideal, intractable, two-phase framework to compare, analyze, and combine these diverse URL paradigms through a unifying thread. We demonstrate how this framework can be used to derive new algorithms by intelligently combining various paradigms on both discrete and continuous environments.",
      "published": "2026-12-04T17:10:24Z",
      "abstract_url": "http://arxiv.org/abs/2612.07822v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07822v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks",
      "authors": [
        "Xiangyi Li",
        "Bingran You",
        "Bo Liu",
        "Wenjun Ke",
        "Shuyi Wang",
        "Felix Schwarzfischer",
        "Ria Rosenauer",
        "Min Chen",
        "Carrie Chen",
        "Patrick Butler",
        "Binxu Li",
        "Wenbo Chen",
        "Hanchung Lee"
      ],
      "abstract": "Reinforcement learning (RL) is widely used to train coding and terminal agents. In science, however, published RL work mostly trains on single-turn questions, or trains agents on one task domain and tests them on that domain alone. Whether gains from agentic RL on research tasks in one science transfer to other sciences and beyond remains unknown. We introduce Feynman-0 Flash, an agentic model for science trained with RL from GLM-5.3-Flash on physicist-written physics research tasks, rewarded only by programmatic tests. Trained on physics alone, it scores above GLM-5.3-Flash on all five benchmarks we ran, including coding on Terminal-Bench 4.0. On Terminal-Bench-Science, it scores 10.0% pass@1 against 4.8%, Artificial Analysis's published score for GLM-5.3-Flash, and over all its trials, five of the six tasks it solves that our run of GLM-5.3-Flash did not lie outside physics. A case analysis of these tasks points to general research behaviors, such as checking outputs against the task's criteria and sustained long-horizon effort. Agentic RL on a single, well-specified science is a practical path to improving models across domains. The blog post and model are at https://benchflow.ai/feynman-0.",
      "published": "2026-12-04T17:00:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.07814v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07814v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "EMG: Towards Expressive and Open-World Multimodal Scene Graph Generation",
      "authors": [
        "Xuanming Cui",
        "Chionh Wei Peng",
        "Adriel Kuek",
        "Ser Nam Lim"
      ],
      "abstract": "Traditional video scene graphs remain largely constrained to single visual modality with close-world, low-level visual primitives, simplifying dynamic scenes into a flattened set of trivial triplets that fail to capture the rich information of real-world multimodal media. To overcome these limitations, we introduce the Expressive Multimodal Graph (EMG) generation task. EMG extracts structured, high-order knowledge such as named entities, conversations, claims, and events across real-world videos of various length. To allow for better expressiveness beyond flattened scene graphs, we build EMG as an expressive hierarchical graph, where nodes store entity attributes and encapsulate nested subgraphs for complex structures such as conversations and events. To benchmark this task, we curate EMG-5K, comprising 5K videos annotated with fine-grained EMGs via an agentic pipeline under automated quality verification, alongside EMG-score, a new metric that evaluates underlying semantic fidelity rather than recall-based metrics. Finally, we present StreamEMG, a Multimodal Large Language Model (MLLM)-based streaming architecture that scales to arbitrary video durations by iteratively updating an external graph memory, optimized via multi-turn reinforcement learning with dense per-step rewards. Built on this framework, our 2B StreamEMG achieves 23.6 EMG-score, outperforming zero-shot Qwen3.5-27B (5.3) by more than 4x, establishing a strong baseline towards realistic scene graph generation.",
      "published": "2026-12-04T16:43:06Z",
      "abstract_url": "http://arxiv.org/abs/2612.07782v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07782v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "Physics-Informed Neural Operator Surrogate for FeNAND Retention Prediction",
      "authors": [
        "Gyujun Jeong",
        "Sungwon Cho",
        "Minji Shon",
        "Namhoon Kim",
        "Prasanna Venkatesan",
        "Woohyun Hwang",
        "Kwangyou Seo",
        "Suhwan Lim",
        "Wanki Kim",
        "Daewon Ha",
        "Rishikesh Ranade",
        "Kihang Youn",
        "Ram Cherukuri",
        "Yiyi Wang",
        "Suman Datta",
        "Asif Khan",
        "Shimeng Yu"
      ],
      "abstract": "Retention analysis of ferroelectric field-effect transistors (FeFETs) requires repeated, computationally expensive technology computer-aided design (TCAD) simulations. We develop a physics-informed neural operator (PINO) surrogate for ferroelectric NAND (FeNAND) with a gate stack of hafnium zirconium oxide (HZO)/Al$_2$O$_3$/HZO. PINO predicts trap occupancies and polarization fields after retention, using TCAD-derived trap capture-emission and polarization equations as training constraints. These constraints, applied up to $10^5$ s, improve threshold-voltage prediction at retention times beyond the $10^3$-s TCAD training range. A separately trained current-voltage (I-V) model converts the predicted state into transfer curves. In blind tests where TCAD retention results were excluded from training, the combined model gives mean absolute threshold-voltage errors of 7.1 mV for erased (ERS) and 6.8 mV for programmed (PGM) states. Data-only Fourier neural operator (FNO) predictions lead to large threshold errors or thresholds outside the read range. GPU prediction provides a speedup of $>10^6$ over TCAD retention-and-read simulations. A Verilog-A implementation reproduces the I-V model predictions in a SPICE simulator. This framework provides a faster route to retention analysis in early-stage FeNAND studies.",
      "published": "2026-12-04T16:32:18Z",
      "abstract_url": "http://arxiv.org/abs/2612.07765v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07765v1",
      "categories": [
        "physics.comp-ph",
        "cs.AI",
        "cs.ET",
        "cs.LG"
      ]
    },
    {
      "title": "Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection",
      "authors": [
        "Cheng Yan",
        "Steven Adriaensen",
        "Johannes Hog",
        "Herilalaina Rakotoarison",
        "Tom Viering"
      ],
      "abstract": "Learning curves describe how a machine learning algorithm's performance changes with more training data. In applications where data collection or annotation is costly, learning curves can be extrapolated to estimate future data requirements and reduce labeling waste. However, extrapolation remains challenging when curve shapes vary substantially across learners and tasks. Existing Bayesian curve extrapolators rely on hand-designed synthetic priors, which are difficult to specify manually for such heterogeneous curve distributions. Instead, we train a state-of-the-art transformer architecture directly on real learning curve data. We design a curve augmentation scheme and combine it with a content-free register token, yielding Real-LC-PFN, a generic learning curve extrapolator. Building on it, we investigate which readily available contextual information improves extrapolation. We find that conditioning on learner identity and observed training performance helps, whereas dataset meta-features do not. This leads to CTX-LC-PFN, a context-aware extrapolator. We instantiate and evaluate our approach on LCDB 1.1, the largest benchmark of sample-wise learning curves for tabular classification, where our methods improve extrapolation accuracy and uncertainty calibration. Furthermore, we evaluate our extrapolators on a sequential data-collection task called Learn-Optimize-Collect (LOC). We significantly improve over parametric baselines, such as power laws, wasting less labeling budget, reaching the target performance more often, and reducing decision time by up to two orders of magnitude.",
      "published": "2026-12-04T16:06:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.07730v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07730v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation",
      "authors": [
        "Wei Li",
        "Jingge Xiao",
        "Xiaofan Li",
        "Li Sheng",
        "Meng Li",
        "Haipeng Dai",
        "Guihai Chen"
      ],
      "abstract": "Generating time series from textual descriptions requires a model to synthesize a realistic signal that follows an underspecified natural-language condition. Existing methods usually learn a direct text-conditioned mapping, which places semantic grounding, multimodal uncertainty, and waveform synthesis inside a single conditional generator. This design offers no explicit mechanism for localizing where generation should start in the empirical distribution of time series, leaving text alignment and distributional fidelity to be balanced implicitly. We propose ProtoFlowTS, a three-stage route-retrieve-refine framework to address these issues. The framework first learns a VQ-VAE latent space from time series alone, then constructs a frozen training-only prototype repository, and finally routes each query to semantic prototype families, retrieves a family-aware latent start state, and refines it through residual latent flow. The retrieved prototype is therefore an initialization rather than the final answer, while the learnable flow models the remaining query-specific correction. Experiments on six benchmarks show that ProtoFlowTS improves the alignment-fidelity trade-off over recent text-conditioned generators of time series. Embedding-space, transfer, and anti-copy analyses further indicate that routing-guided retrieval improves latent-space localization while preserving generation beyond direct memorization.",
      "published": "2026-12-04T16:05:15Z",
      "abstract_url": "http://arxiv.org/abs/2612.07725v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07725v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Sensing Downstream Uncertainty via Spectral-Adaptive Conformal Prediction",
      "authors": [
        "Luis Marchante Arjona",
        "Protim Bhattacharjee",
        "Peter Jung"
      ],
      "abstract": "Machine learning models onboard Earth observation platforms increasingly perform critical tasks autonomously, yet incoming sensor data can be degraded by calibration drift, detector artifacts and noise. Such disturbances shift the distribution between calibration and inference data without changing scene semantics: covariate shift. To study such integrated sensor-AI systems we turn to conformal prediction, which returns a set of labels rather than a point prediction and carries a finite-sample, distribution-free coverage guarantee: the true label lies in the prediction set with probability at least $1-α$, provided calibration and test data are exchangeable. Distribution shift breaks exactly this condition. This work proposes a label-free framework that restores it. A first-order perturbation analysis identifies two quantities governing how far a prediction can move: the magnitude of the corruption, measured by the reconstruction error of a frozen autoencoder, together with the local sensitivity of the model, measured by its input-output Jacobian. Their product defines an ordinal score that partitions the input space into separately calibrated groups, a conformal Mondrian construction, so that the shift is absorbed among groups rather than corrected by density ratios. The framework requires no labels, no access to the test inputs and no retraining, reducing to one threshold per group. Across five remote sensing datasets spanning hyperspectral, multispectral and aerial imagery, three tasks, four CNN and foundation models and four corruption types, it attains the $1-α$ level in up to 89% of configurations against 41% for weighted conformal prediction, the standard baseline under shift. It is optimal in the undercoverage versus set size trade-off in eight of ten dataset and severity pairs, with the most stable coverage across methods and provides operating limits at deployment.",
      "published": "2026-12-04T16:02:37Z",
      "abstract_url": "http://arxiv.org/abs/2612.07719v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07719v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CV",
        "eess.IV"
      ]
    },
    {
      "title": "STORM: Simplicial Topological Recurrent Models",
      "authors": [
        "Mohamed Salah Jebali",
        "Claudio Battiloro",
        "Elvin Isufi"
      ],
      "abstract": "Many dynamical systems, from traffic networks to water infrastructure, involve signals and interactions across nodes, edges, and higher-order groups. Existing temporal models often ignore this structure or use it only as preprocessing, while graph-based approaches remain limited to pairwise relations. We introduce Simplicial Topological Recurrent Models (STORM), recurrent architectures on simplicial complexes that embed simplicial operators into memory gates, allowing topology to shape hidden-state dynamics over time. We prove permutation equivariance, finite-horizon stability to bounded admissible topology perturbations, and a Rademacher-complexity generalization bound with explicit temporal dependence. Experiments on four datasets spanning traffic, hydraulic, and power systems show that STORM outperforms the strongest baselines at long forecasting horizons, with error reductions of up to 50%. For node-only forecasting, STORM and LightSTORM are highly competitive with strong graph models, with LightSTORM using up to roughly two orders of magnitude fewer parameters. Ablations further support the role of cross-order coupling and topology-aware hidden-state dynamics, even without observed edge inputs. Code available at: https://github.com/salahjebali/STORM.",
      "published": "2026-12-04T15:52:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.07701v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07701v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits",
      "authors": [
        "Yuxiang Lu",
        "Dongjie Wang",
        "Yanjie Fu",
        "Yanyong Huang",
        "Dong Han",
        "Wei Fan"
      ],
      "abstract": "Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and rivals official Instruct performance, surpassing it on several benchmarks. Gains across 24 external mathematical views accompany generally modest non-mathematical degradation, with domain-specific losses. Programmatic reasoning emerges as a transient behavioral scaffold: Python code generation and simulated execution follow inverted-U trajectories across three dynamic Text seeds and Uniform, as do global and conditional execution benefits across three dynamic seeds, while accuracy rises. Forking matched R5 checkpoints into live Python training sustains tool invocation and improves tool-enabled accuracy at a cost to tool-free performance. Extending one online lineage to R17 reveals a mirrored failure mode: tool invocation rises while accuracy falls in both inference modes. These findings show that sustained self-improvement can accompany reductions in complexity and that strategy utilization is not a monotonic proxy for reasoning capability.",
      "published": "2026-12-04T15:41:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.07676v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07676v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones",
      "authors": [
        "Xiaoning Yu",
        "Lei Liu",
        "Wuyang Zhang",
        "Jiahui Huang",
        "Bin Li"
      ],
      "abstract": "Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the language model itself contributes. We introduce a controlled evaluation protocol to measure how much usable scientific knowledge a zero-shot LLM brings beyond its tools. Every policy reads the same tool briefing, acts inside one bounded contract, and is evaluated on a frozen test set against static, regime-conditioned, and supervised baselines built from the same inputs. We apply it to tropical cyclone forecasting on 1,433 cycles from two held-out seasons. We find that safety comes from the contract, not the language model. Without it, 43-45% of freely generated positions land more than 2,000 km off track. Inside it, zero-shot LLMs from 7B to 120B, including a reasoning model, add no measurable skill over static combinations, and decisive prompting makes them worse. Fine-tuning the same model on prior seasons matches the supervised baseline, so case-specific skill comes from supervision, not from the zero-shot LLM. We release the briefings, reference baselines, test manifest, and code as a tropical cyclone testbed and a reusable protocol for scientific LLM agents.",
      "published": "2026-12-04T15:24:39Z",
      "abstract_url": "http://arxiv.org/abs/2612.07644v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07644v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Logarithmic Interventions Suffice for Nonlinear Causal Representation Learning",
      "authors": [
        "Haofan Cao",
        "Zichen Hao",
        "Zhichao You",
        "Liang Guo",
        "Tianrui Li"
      ],
      "abstract": "Causal representation learning aims to recover latent variables and their causal graph from nonlinear observations. However, existing identifiability results leave open full recovery under hidden multi-node intervention targets and replacement laws that vary across targets and environments. In this work, we show that same-unit factual-interventional pairs separate target identification from causal ordering. A minimum-code criterion over candidate residual charts and binary target codes recovers residual coordinates and intervention signatures (binary environment-target patterns) by selecting a minimum Hamming weight code consistent with paired invariances. After this alignment, coordinatewise normalization of environment density ratios isolates causal-order information from replacement distributions. We then introduce Conditional-foliation peeling (CFP), which compares the oriented-foliation structure of the resulting conditional CDFs to identify and recursively remove sinks, variables with no remaining children. For smooth scalar invertible-noise SCMs with an invertible decoder and fixed conditional supports, the paired laws identify endogenous variables up to permutation and componentwise strictly monotone transformations and recover the entire DAG, assuming positive paired-support densities and Terminal-response faithfulness (TRF). Any distinct nonzero signatures suffice, including codes of arbitrary rank and nesting. Matching upper and lower bounds show that the minimax number of labeled intervention environments, excluding the factual environment, is exactly $\\lceil\\log_2(d+1)\\rceil$ for $d\\ge2$.",
      "published": "2026-12-04T15:24:16Z",
      "abstract_url": "http://arxiv.org/abs/2612.07642v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07642v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "math.ST",
        "stat.ML"
      ]
    },
    {
      "title": "Solving Undiscounted Robust MDPs with General Uncertainty Sets",
      "authors": [
        "Linus Heck",
        "Kittiphon Phalakarn",
        "Yun Chen Tsai",
        "S. Akshay",
        "Sebastian Junges"
      ],
      "abstract": "Robust Markov decision processes (MDPs) model decision-making when the transition probabilities are known only to lie in uncertainty sets, such as KL-divergence or \\(L_p\\)-norm balls constructed from data. We study the undiscounted, indefinite-horizon setting, where the agent maximizes the worst-case expected total reward. Existing methods for this setting require uncertainty sets to be either polytopic or constant-support, excluding many uncertainty sets arising naturally from data. We give the first algorithm for uncertainty sets that need be neither polytopic nor constant-support. Our algorithm combines value iteration from below with a novel Bellman-like operator that provides a sound upper bound and hence a precision-based stopping criterion. In doing so, it addresses the difficulties posed by zero-reward states without requiring additional types of queries or structural modifications to the model. We conduct an experimental evaluation on MDPs from 24 standard benchmark families with up to millions of states. The experiments demonstrate that the new algorithm is competitive with prior baselines on constant-support models and that the novel algorithm efficiently handles arbitrary-support uncertainty sets with only limited additional overhead.",
      "published": "2026-12-04T14:55:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.07599v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07599v1",
      "categories": [
        "math.OC",
        "cs.AI",
        "cs.LG",
        "cs.LO"
      ]
    },
    {
      "title": "Out of Book: Predicting Human Chess Moves When Opening Theory Disappears",
      "authors": [
        "Maria Rigaki",
        "Sebastian Garcia"
      ],
      "abstract": "Models trained on millions of online chess games can predict which move a human player of a given rating will choose. Standard chess, however, rewards memorization of opening theory, making it unclear how well these models generalize beyond familiar openings. We study this question in Chess960, a variant that randomizes the starting position of the pieces behind the pawns, reducing the usefulness of memorized opening lines. This setting allows us to examine whether better in-distribution prediction translates into better zero-shot transfer and adaptation. Comparing the same Lichess players in both variants, we find that Maia-3 predicts Chess960 moves markedly worse, with perplexity 1.6 to 1.9 times as high. Larger versions of the model predict standard chess better but Chess960 worse. This reversal is concentrated in the first 10 plies (five moves by each player), which standard evaluations exclude. Despite poorer zero-shot transfer, larger models adapt better: the largest model, fine-tuned on 256 Chess960 training games, outperforms the smallest model, fine-tuned on 65,536 games. Improvements extend to new players and previously unseen starting positions, with little loss in standard chess prediction. We introduce held-out test sets as a benchmark for human-move prediction beyond familiar openings.",
      "published": "2026-12-04T14:55:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.07598v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07598v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Self-Adaptive Online Continual Learning with Certified Timeliness on Embedded GPUs",
      "authors": [
        "Zexin Li",
        "Nikil Dutt",
        "Jun Sheng",
        "Arvind Easwaran",
        "Cong Liu"
      ],
      "abstract": "Online continual learning (OCL) lets safety-critical autonomous embedded systems adapt to environments that shift faster than fleet-trained models or cloud round-trips can follow. Perception must meet hard sub-second deadlines on one embedded GPU shared with training, yet existing runtimes serialize or coarsely alternate the two, underusing the GPU with no inference-timing guarantee. We present AOCL, a self-adaptive runtime co-running OCL training and inference that is timing-scoped, practical, and generalizable. Its Unified Adaptation Metric (UAM) couples streaming-accuracy drift to training-batch granularity; a lightweight feedback controller co-schedules both. Analysis bounds state recurrence, constant-sign sweeps, and per-window execution demand. Arrival-curve analysis gives inference-delay certificates under an explicit service contract; board measurements assess that contract under bursts and deadline changes. On Jetson Orin Nano and AGX Orin, AOCL achieves up to 11.6$\\times$ and on average 5.15$\\times$ higher training throughput than the strongest serialized and alternating baselines, with the lowest or tied-lowest deadline-miss rate in 13 of 15 measurements. Case studies on a high-fidelity driving simulator and a physical soft robot confirm practicality.",
      "published": "2026-12-04T14:50:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.07583v1",
      "pdf_url": "https://arxiv.org/pdf/2612.07583v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    }
  ]
};
