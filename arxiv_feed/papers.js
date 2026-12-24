const PAPERS_DATA = {
  "last_updated": "2026-12-24 05:45:53 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts",
      "authors": [
        "Hongbo Zhao",
        "Fanhu Zeng",
        "Mingkun Yang",
        "Fei Zhu",
        "Zhibo Yang",
        "Shuai Bai",
        "Gaofeng Meng",
        "Zhaoxiang Zhang"
      ],
      "abstract": "Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \\textit{(i)} apparent sparsity under low-precision representation, and \\textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\\textbf{D}elivered-\\textbf{E}nergy \\textbf{S}pectral \\textbf{A}llocation), a spectral merging method that explicitly reallocates expert-level delivered energy while preserving a shared spectral frame. DESA introduces controlled budget equalization across experts together with retention floors that prevent under-allocation to experts whose capabilities are sensitive to reduced budget. Across both language and vision-language RLVR expert pools, DESA consistently outperforms strong baselines in average accuracy and recovery. Our results identify explicit delivered-energy allocation as a key ingredient for merging RL-trained experts. Code has been released at https://github.com/bjzhb666/DESA.",
      "published": "2026-12-23T18:53:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.39741v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39741v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Auditing language models trained to deny their behaviors: What statement likelihoods reveal",
      "authors": [
        "Yosef Sokol"
      ],
      "abstract": "Developers and auditors need to detect behaviors that language models were trained to deny. Current auditing techniques typically require either prompting the model to generate revealing text or accessing its internal activations. We present a black-box method that requires neither, and we evaluate it in four preregistered experiments. Given a list of candidate hidden behaviors, we write one-sentence statements describing each one, compute the model's token log-probabilities for them relative to neutral control statements, and apply a fixed rule to select one candidate. We tested it on AuditBench, whose target models were adversarially trained to avoid confessing their hidden behavior. We derived a decision rule from an earlier experiment on the same models. With new statements, it identified the hidden behavior in 48/56 models (chance 1/14) and in 7/13 held-out variants of these models. In exploratory analyses, we measured each statement's probability relative to the base model. On this measure, statements of the hidden behavior scored higher than those of other behaviors when adversarial training used supervised fine-tuning. They scored lower when adversarial training used Kahneman-Tversky Optimization, which penalizes confessions. The rule takes this difference into account by selecting the highest-scoring candidate in the first case and the lowest-scoring in the second. We also tested a model outside AuditBench that was trained on documents describing 51 biases. We paired each bias with a matched bias that we invented, and in nearly all pairs, statements of the documented bias scored higher. The method requires both a reference, such as a set of other models, and a list of candidate behaviors, so it tests named behaviors and cannot discover others. It also does not distinguish between a behavior the model exhibits and one described in its training text.",
      "published": "2026-12-23T18:37:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.39708v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39708v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "ResearchTree: Measuring the Research Horizon of Language Models",
      "authors": [
        "Zechen Zhang",
        "Yikun Ding",
        "Junkai Wang",
        "Junyuan Hong",
        "Jingjia Peng",
        "Takuma Akimoto",
        "Fien Apers",
        "Sk Ruhul Azgor",
        "Andrea Crisanti",
        "Emine Ertugrul",
        "Zhen-Mu Hong",
        "Tomoi Koide",
        "Matthias Lanzinger",
        "Yao Li",
        "Juan Miguel Nieto García",
        "Matteo Paoluzzi",
        "Trifce Sandev",
        "Zhanchun Tu",
        "Antoine Vinciguerra",
        "Pengcheng Wei",
        "Kewen Wu",
        "Yilin Ye",
        "Xin Zheng",
        "Yan Zhong",
        "Hong Zhou",
        "Dianzhuo Wang"
      ],
      "abstract": "How capable are language models at research? We measure how much of existing human research a model can reconstruct on its own, from a single step up to a whole paper. We introduce ResearchTree, which turns a research paper into a tree of self-contained problems, from its main result down to atomic steps with solutions taken from the paper. The model under test answers every problem independently, and a judge scores each answer against the paper's derivation beneath it. Two measurements follow. The research horizon is the problem size, in atomic steps, at which a model's expected score falls to one half. The decomposition curve shows how much of a paper a model recovers as it is given in smaller parts, and its deficit is the share still missed, averaged across decomposition levels. On 40 recent theoretical papers and ten models, the strongest models solve almost every atomic step but recover much less of each whole paper. Research horizons range from under one step to about 30 and differ several-fold between fields. Across the three most recent frontier releases, the horizon has doubled roughly every four months and the deficit has halved roughly every eight months. When a model falls short on a whole paper, the judge attributes most of the lost score to omitted parts of the derivation rather than errors. Built automatically from newly posted papers, ResearchTree is both a dynamic benchmark, renewed after every model release, and a training environment. We propose Curriculum RL, which trains a model bottom-up through the trees, from atomic steps to larger composite problems; on Qwen3.5-9B it transfers to unseen papers and outside benchmarks and outperforms standard mixed-batch RL under both the reward judge and an independent judge. We release ResearchTree as a public dataset (40 trees, 2,065 problems, 20,650 answers, 62,540 judgments) with code to build new trees.",
      "published": "2026-12-23T18:35:56Z",
      "abstract_url": "http://arxiv.org/abs/2612.39702v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39702v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Compact Spatiotemporal Representations via Summary Tokens for Human Intracranial Recordings",
      "authors": [
        "Mohammad Hosseini",
        "Enes Burak Bilgin",
        "Eray Erturk",
        "Alireza Habibzadeh",
        "Alper Ozdemir",
        "Saba Hashemi",
        "Parastoo Azizeddin",
        "Didem Zeynep Unal",
        "Lucine L. Oganesian",
        "Maryam M. Shanechi"
      ],
      "abstract": "Intracranial EEG (iEEG) provides high-resolution measurements of human brain activity, but building models that transfer across subjects and tasks is complicated by irregular electrode placement and by downstream tasks that rely on within-channel temporal dynamics and cross-channel population activity to different degrees. Existing iEEG foundation models typically preserve channel-level structure during pretraining while leaving cross-channel aggregation to downstream adaptation, where labeled data are limited. We introduce a factorized spatiotemporal masked autoencoder for iEEG foundation modeling that preserves channel-level tokens while learning two complementary summary representations: temporal summary tokens that aggregate information within each channel and spatial summary tokens that aggregate information across channels. During pretraining, an information bottleneck enforces reconstruction through these summary tokens, explicitly encouraging them to capture temporal and population-level structure. For downstream decoding, we use the learned summary representations across a range of iEEG tasks. Our results show that explicitly training the summary representations during pretraining improves downstream transfer across tasks with different spatial requirements. Also, we show that these representations capture task-relevant information and selectively aggregate signals from channels and time patches that contribute to downstream decoding. Finally, across diverse iEEG datasets spanning a wide range of decoding tasks, our model outperforms prior iEEG foundation models.",
      "published": "2026-12-23T18:34:36Z",
      "abstract_url": "http://arxiv.org/abs/2612.39699v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39699v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "q-bio.NC"
      ]
    },
    {
      "title": "Session Master Kit: Running a Long-Lived Autonomous Loop",
      "authors": [
        "Leszek Sliwko"
      ],
      "abstract": "Coding agents based on large language models (LLMs) can work for hours, but a session ends or is summarized when its context window is full, and every later request processes the text in the window again. This paper presents Session Master Kit, an open-source coordination kit that keeps an autonomous loop of such agents running across many sessions. One long-lived master session plans and reviews, worker agents from several providers implement the changes, and one human decides. First, decisions persist: tasks, questions, and answers live in an append-only ledger, and a hook can hold compaction back while the master's handover note is out of date. Second, token use is managed through context limits, a short start load, a search index, and model tiers. One developer used the kit in four projects; 1,409 of the 1,498 tasks in the ledger were done at the time of the snapshot. Between two recorded periods, the average context per request of the main sessions fell from about 380k to 185k tokens. With the routine functions automated, a single master session coordinated several projects side by side. In recorded lookups, the index returned 19% less text than the first step of the agents' own text search for documentation and 61% less for code. A separate reviewer agent reported 331 candidate faults and missing tests in the first rounds of 21 review jobs, before release; in a blind trial, single reviews found more than one joint review.",
      "published": "2026-12-23T18:30:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.39690v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39690v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Seeing Behind the Frames: Amortized Scene Completion from Sparse Posed Views with Depth-Distilled, Geometry-Prior Attention",
      "authors": [
        "Sanjeev Manivannan",
        "Vinay Chennamolla",
        "Sharanya Gupta Shathavelli",
        "Ashish Reddy Tummuri"
      ],
      "abstract": "A few photos of a room show only part of it, yet people readily guess what lies behind the sofa. Recent 3D foundation models rebuild the visible part of a scene well, but their training never asks about the rest. We study amortized completion: from k posed RGB frames, answer whether any 3D point is surface, including points no frame saw. We start with a small encoder that combines views using only their camera poses. Trained to predict unseen views, it locates objects better than raw features with poses when views are few, but its errors stay large, because a pose does not say how far away things are. This motivates our main model, which distils depth from a frozen LiDAR autoencoder, turns each patch into an uncertain 3D point, and lets patches of different views attend to each other when they may be the same place. We train it with questions that can be inferred from the given frames, and a teacher that sees the answers. On held-out ARKitScenes rooms, this training pipeline lifts the VGGT, CUT3R and Point3R architectures from 0.17-0.23 to 0.56 F1 on unseen surface, in every room. Inside the pipeline, our attention recovers more hidden surface than the VGGT and CUT3R mixers, at a cost linear in k.",
      "published": "2026-12-23T18:15:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.39658v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39658v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.IT",
        "cs.LG"
      ]
    },
    {
      "title": "Expert Learning and Aggregation for ECG Classification: Accurate Without Pre-training",
      "authors": [
        "Ya Zhou",
        "Mengyu Duan",
        "Xiangjie Li",
        "Zhaohong Sun",
        "Huaibing Cheng",
        "Jing Yuan"
      ],
      "abstract": "Deep learning has substantially advanced automated electrocardiogram (ECG) analysis, with recent approaches increasingly leveraging large-scale pretraining. However, large-scale pretraining often requires substantial training data and computational resources. In this work, we propose ELA-ECG, a two-stage framework that combines expert learning and aggregation for ECG classification without relying on large-scale pretraining. In the first stage, we develop tailored training strategies for xresnet1d-based ECG models to obtain strong ECG-specific experts. In the second stage, we develop an expert aggregation network that integrates multiple experts using dense and sparse aggregation strategies. Extensive experiments on the PTB-XL and EchoNext benchmarks, comprising 21,799 and 82,543 ECG recordings, respectively, demonstrate the effectiveness of ELA-ECG. The dense variant, with 9.6 million active parameters, achieves state-of-the-art performance among 14 recent methods on six of the seven evaluated multi-label classification tasks, while the sparse variant ranks among the top three methods with approximately 1 million active parameters. These results demonstrate the potential of expert learning and aggregation as an alternative to large-scale pretraining for effective ECG classification.",
      "published": "2026-12-23T18:00:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.39629v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39629v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "stat.AP"
      ]
    },
    {
      "title": "SIEVE: Schema-Adaptive Moral Evidence Selection for Large Language Models",
      "authors": [
        "San Kim",
        "Jihyun Lee",
        "Yejin Jeon",
        "Xiaoyuan Yi",
        "Xing Xie"
      ],
      "abstract": "Moral judgments of large language models (LLMs) depend on which moral considerations are applied to a scenario, yet prompting methods leave this choice implicit and unlearned. We propose SIEVE (Schema-Informed Evidence Valuation and Exposure), which is a framework for scenario-adaptive selection of moral evidence. Grounded in Neo-Kohlbergian theory, SIEVE generates arguments from three complementary moral schemas, and a learned gate allocates how much of each argument a frozen target LLM observes. The gate is warm-started on a small set of LLM-labeled scenarios and then optimized with outcome rewards from human community judgments. Across three moral reasoning benchmarks and two target LLMs, SIEVE achieves the best average performance, outperforming prompting and reinforcement learning baselines. Human evaluation shows that the gate's schema selections become increasingly aligned with human judgments of schema appropriateness over training. Ablations further show that the gains stem from the direction of allocation: which moral lens is emphasized for each scenario matters more than the amount of evidence the target sees.",
      "published": "2026-12-23T17:45:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.39601v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39601v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Recovering identifiable principal eigenvectors: sparsity, regularized autoencoders, and independent principal component analysis (part I: linear perspective)",
      "authors": [
        "Fahdi Kanavati",
        "Lucy Katsnith"
      ],
      "abstract": "Principal component analysis (PCA) is intrinsically connected to linear autoencoders. This connection does not disappear when autoencoders are regularized. In this manuscript, we present a view for understanding regularized autoencoders, including sparse autoencoders, through PCA. This begins with understanding when linear PCA fails to be identifiable. Linear PCA recovers orthonormal principal eigenvectors of the covariance matrix by successively maximizing projected variance, resulting in uncorrelated components. However, when two or more components have equal (or nearly equal) variances, their corresponding eigenvectors are theoretically (and practically) unidentifiable. This identifiability failure stems from linear PCA maximizing statistical independence only up to second order. Dropping this second-order restriction, to seek orthonormal principal eigenvectors that maximize statistical independence, improves identifiability and yields a hybrid of linear PCA and independent component analysis (ICA), which we call independent PCA. Independent PCA explains the underlying mechanism of a class of regularized autoencoders, including sparse autoencoders. Following detailed, illustrated preliminaries on identifiability, PCA, ICA, and autoencoders, we show how and when tied and untied regularized autoencoders perform independent PCA: characterizing their solutions under Gaussian, sub-Gaussian, and super-Gaussian (sparse) source priors, determining identifiability conditions, showing what occurs with misspecified priors, and, from stationary-point analyses, deriving analytical upper bounds on regularization strength, which help determine suitable values to avoid dead features. Experiments confirm the proposed view. Independent PCA reframes regularized autoencoders, including sparse autoencoders, around a fundamental, structure-revealing concept: eigenvectors.",
      "published": "2026-12-23T17:41:36Z",
      "abstract_url": "http://arxiv.org/abs/2612.39595v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39595v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping",
      "authors": [
        "Amit Kumar Singh Yadav",
        "Kratika Bhagtani",
        "Robert Xu"
      ],
      "abstract": "In Transformer- and Conformer-based speech recognition models, each encoder block processes the output of the preceding block. When a speaker is far from the microphone, or speaking in a noisy environment, subtle acoustic features are important for recognizing the speech. We show that these frame-level acoustic features are, on average, harder to predict from the last encoder block than from the first. To address this, we propose Deep Cross-Layer Attention (DCA) to give later blocks access to speech features from earlier blocks. We also introduce Looping to repeat the last few encoder blocks when the model is uncertain about its predictions. We apply our method to eight open-weight speech recognition models: Whisper-v3-Turbo, Distil-Whisper-3.5, Parakeet-TDT-0.6B, Qwen3-ASR-0.6B, Cohere-Transcribe-2.0, Musci-Qwen-2B, TheStageAI's Whisper-Turbo and Oruk-Fourier-2B. We evaluate these models on ten public test sets from the Hugging Face OpenASR benchmark. On the seven standard test sets, our selected configurations reduce the average word error rate (WER) by 0.14 to 2.66 percentage points for six of the eight models. On far-field speech from Treble10 with added background noise at a signal-to-noise ratio of 5 dB, WER decreases for all eight models, with an average reduction of 2.72 percentage points.",
      "published": "2026-12-23T17:37:18Z",
      "abstract_url": "http://arxiv.org/abs/2612.39586v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39586v1",
      "categories": [
        "eess.AS",
        "cs.AI",
        "cs.CL",
        "cs.LG",
        "cs.SD"
      ]
    },
    {
      "title": "OcMAE: Ocean Masked Autoencoders for Biogeochemistry Prediction",
      "authors": [
        "Zuchuan Li",
        "Kaishan Song",
        "Changyou Chen",
        "Yibin Huang",
        "Weiyi Tang",
        "Weilei Wang"
      ],
      "abstract": "Learning from sparse labeled data remains a central challenge in machine learning. While large-scale pretraining has driven major advances in domains such as computer vision and natural language processing, its potential for scientific data remains largely unexplored. We introduce Ocean Masked Autoencoders (OcMAE), a self-supervised framework that learns representations from large-scale satellite observations spanning 2003-2023 to improve downstream prediction tasks in ocean biogeochemistry. OcMAE incorporates two key components. First, it discretizes continuous satellite observations into bins, facilitating representation learning while naturally accommodating missing values. Second, it leverages large-scale satellite observations for self-supervised pretraining, enabling the model to learn informative representations of underlying biogeochemical processes. We establish a connection between masked reconstruction and the tracer transport equation, providing a physical interpretation of the learned representations and their relevance to ocean biogeochemical processes. We evaluate OcMAE on nine downstream tasks spanning different levels of data availability and complexity. OcMAE outperforms strong baselines, including random forests (RF), extreme gradient boosting (XGB), and tabular prior-data fitted networks (TabPFN), on three tasks. However, RF and XGB remain competitive and achieve better performance on certain downstream tasks, such as net primary production (NPP). These results demonstrate that large-scale self-supervised pretraining on satellite observations can improve predictive performance on selected ocean biogeochemistry tasks. We hope this work provides a useful baseline and stimulates further research into improving global ocean biogeochemical predictions through transferable representations learned from abundant unlabeled scientific data.",
      "published": "2026-12-23T17:19:08Z",
      "abstract_url": "http://arxiv.org/abs/2612.39547v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39547v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "physics.ao-ph"
      ]
    },
    {
      "title": "From Observed Trade-Offs to Learned Behavior in Autonomous Driving",
      "authors": [
        "Mohammad Elayan",
        "Yongju Kim",
        "Soyoung Ahn",
        "Wissam Kontar"
      ],
      "abstract": "Autonomous vehicles (AVs) in mixed traffic face a fundamental tension: risk, flow, and smoothness compete at every timestep, and the right balance depends on context. Most control approaches collapse this tension into a single scalar objective shaped by engineering judgment. This paper takes a different path. We extract behavioral trade-offs from naturalistic AV trajectory data, formalize them as an empirical Pareto surface, and let a reinforcement learning agent discover how to navigate them. Six metrics spanning three behavioral alignment dimensions are reformulated for real-time computation from kinematic observables alone. A reinforcement learning agent then learns to modulate car-following behavior within a behaviorally heterogeneous AV population, guided not by prescribed targets but by what real vehicles have demonstrated is achievable. The resulting policy improved all three dimensions and reduced both individual and co-occurring violations. When deployed without retraining on five unseen scenarios spanning the Highway Capacity Manual facility hierarchy, it adapted its strategy to each context, producing behaviors that were neither programmed nor encountered during training but emerged from a reward signal grounded in observed driving.",
      "published": "2026-12-23T17:15:37Z",
      "abstract_url": "http://arxiv.org/abs/2612.39539v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39539v1",
      "categories": [
        "cs.ET",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Provably Unforgettable RL: Formal Guarantees for Mitigating Catastrophic Forgetting in Continual Reinforcement Learning",
      "authors": [
        "Maksim Anisimov",
        "Matthew Wicker",
        "Francesco Belardinelli"
      ],
      "abstract": "In continual reinforcement learning (CRL), it is often important to reduce the risk of losing the agent's previously acquired skills, commonly known as catastrophic forgetting. Most existing methods attempt to solve this problem with heuristics based on regularisation, replay or policy architecture. Instead, we propose a method which provides formal guarantees for catastrophic forgetting mitigation when training one shared policy without access to old-task data. We introduce Provably Unforgettable Reinforcement Learning (PURL), the first, to our knowledge, CRL approach that certifies the retained performance of RL policies while adapting to new tasks. Our method bridges together policy certification, model uncertainty and locally invariant domain framework. When compared to state-of-the-art methods, PURL achieves a competitive final average performance while exhibiting the lowest average forgetting, in addition to having a formal upper bound on how much the agent can forget.",
      "published": "2026-12-23T17:12:33Z",
      "abstract_url": "http://arxiv.org/abs/2612.39528v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39528v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor",
      "authors": [
        "Yifei Xu",
        "Rakshanda Agarwal",
        "Leonardo de Oliveira Nunes",
        "Emre Kıcıman",
        "Ranveer Chandra",
        "Tusher Chakraborty"
      ],
      "abstract": "Verifiers are essential for scaling autonomous agents through reinforcement learning, test-time scaling, data synthesis, and evaluation, yet manually authoring them across open-ended environments does not scale. Generating verifiers without ground truth poses two coupled challenges: grounding proposed verifiers for soundness and expanding coverage to catch hidden failure modes. We formulate verifier grounding as a compute-investment problem and show theoretically that probability calibration and resolution, rather than standalone decision accuracy, govern expected investment return. This motivates deploying a single-pass System 1 (S1) decision model not as a substitute for a System 2 (S2) reasoning model, but as a calibrated compute investor governing S2 grounding. We instantiate this paradigm in S1bylSense, where S1 invests S2 sandbox exploration and verifier revision in uncertain proposals while withholding compute on already sound verifiers. Coupled with iterative adversarial probing to expose new failure modes, S1bylSense performs recursive verifier improvement to build reusable grounded verifier suites without oracle trajectories. Across all six enterprise domains of AutomationBench, S1bylSense outperforms ground-truth-free baselines in discriminativeness and guidance quality and delivers top-tier judgment accuracy on a favorable quality-cost Pareto frontier, with ablations demonstrating the distinct contributions of S1 compute investment and adversarial probing.",
      "published": "2026-12-23T17:00:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.39510v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39510v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "The Goodhart mirage: how frontier benchmarks distort rankings and inflate optimization gains",
      "authors": [
        "Fidian Team",
        "Ahmad Beirami",
        "Mert Cemri",
        "Hubert Chen",
        "I-Ju Lin",
        "Ali Parandeh",
        "Reza Pourabolghasem",
        "Mike Watts"
      ],
      "abstract": "Frontier agent leaderboards and optimization pipelines assume that official benchmark verifiers accurately measure task success. We test this assumption across 20 frontier agent benchmarks and 17 frontier models over ~50,000 rollouts, introducing a reference Oracle (agentic verification with human-in-the-loop expert review, ~94% accuracy) to audit official grades. Official grading rejects 31% of valid solutions (69% Recall) while 20% of accepted solutions are invalid (80% Precision), and only 5 of 20 benchmarks meet our thresholds for Precision (80%), Recall (80%), and pairwise rank fidelity (0.50). Our central finding is that ranking and optimization fail under different verifier errors. In static evaluation, leaderboard order depends not on average error rates, but on how each model's Recall-to-Precision ratio varies across models: high-Precision benchmarks can still reverse rankings, while noisy ones can preserve order. Across the 20 benchmarks, these model-correlated errors produce 39 statistically significant pairwise reversals (25 on Harvey LAB alone, inverting its leaderboard), mask 37 of 43 significant model differences on SWE-bench Pro to create false saturation, and remove the two highest-accuracy models from the reported cost-performance Pareto frontier. In optimization, by contrast, false positives distort test-time scaling: under Best-of-n selection on DeepSWE 1.1, scaling from 1 to 32 attempts raises DeepSeek V4.1 Flash's official pass rate from 68% to 97% while true Oracle accuracy rises only from 12% to 15%, creating a Goodhart mirage. Finally, targeted manual test patching on Terminal-Bench 4.1 and DeepSWE 1.1 reduces net errors on fresh rollouts, but still leaves half to two-thirds of official grading errors unresolved and introduces new regressions, showing static test repair alone cannot close the verification gap.",
      "published": "2026-12-23T17:00:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.39507v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39507v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "stat.ME"
      ]
    },
    {
      "title": "Co-Evolving Large Language Model with Vehicle Routing Solver: An LLM-Evolved Hybrid Genetic Search",
      "authors": [
        "Zihao Guo",
        "Yiding Shi",
        "Xia Jiang",
        "Yaoxin Wu",
        "Jie Gao",
        "Andrea Araldo",
        "Awais Hussain Sani",
        "Nassima Ould-Ouali",
        "Mounîm El-Yacoubi"
      ],
      "abstract": "Vehicle Routing Problems (VRPs) are a fundamental class of combinatorial optimization problems aimed to find high-quality routes for vehicles under operational constraints. Despite decades of study in operations research, VRPs remain computationally challenging due to their NP-hardness, with additional difficulty introduced by the diverse constraint structures that arise across different variants. Hybrid Genetic Search (HGS) has emerged as a state-of-the-art metaheuristic framework for many VRP variants. However, its performance still depends heavily on manually designed search operators and empirical parameter tuning, limiting its ability to adapt automatically to complex and diverse problem settings. To address the limitation, we propose EvoHGS, a large language model (LLM)-guided evolutionary framework that automatically improves HGS across the VRP family. EvoHGS integrates LLM-based heuristic generation with evolutionary search, allowing candidate HGS operators to be generated, evaluated, selected, and refined through an iterative optimization process. To further align generation with downstream search performance, EvoHGS uses feedback collected during evolution to finetune the LLM via reinforcement learning. This enables the model to progressively produce operators that are better adapted to the search dynamics of HGS across VRP variants. Experiments on multiple VRP variants show that EvoHGS consistently outperforms the original HGS baseline at the scale used for evolution, remains competitive when the evolved operators are applied to larger instances, and demonstrates promising zero-shot generalization to unseen VRP variants.",
      "published": "2026-12-23T16:07:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.39417v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39417v1",
      "categories": [
        "cs.NE",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay",
      "authors": [
        "Mattia Tamiazzo",
        "Tommaso Danieli",
        "Simone Milani"
      ],
      "abstract": "Continual learning allows biometric identification systems to enroll new subjects without full retraining, but sequential fine-tuning causes catastrophic forgetting. Moreover, the shared parameters that retain old knowledge also expose information about the training samples to membership inference attacks (MIA). Code Division Modulation Layers (CDML) conceal task embeddings behind secret pseudo-random sequences reducing MIA success, but the limits introduced by a shared backbone decrease accuracy unless replay is used. This paper proposes a task-specific adapt-and-modulate strategy for continual gait identification: after the first task the backbone is frozen, each task trains only a Low-Rank Adaptation (LoRA) adapter pair, and a CDML layer modulates the embedding with a per-task secret; Wavelet Generative Replay (WGR) can further replace stored samples with synthetic ones. We evaluate the proposed configurations against replay, regularization, and MIA-defense baselines on three IMU gait datasets (whuGAIT, UCI-HAR, WISDM) with a convolutional and a selective state-space backbone (FB-Mamba), under six inference attacks. With the correct task configuration, adding adapters to CDML improves final mean identification accuracy by 20.5 to 51.5 percentage points across the six dataset--backbone combinations. Moreover, under four different adversarial scenarios with increasing levels of access, membership inference performance remains close to chance when the attacker lacks the task-specific components or possesses those of another task. In contrast, conventional CL adapters and replay-based strategies mitigate forgetting but, without CDML, exhibit greater information leakage.",
      "published": "2026-12-23T15:38:14Z",
      "abstract_url": "http://arxiv.org/abs/2612.39364v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39364v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail",
      "authors": [
        "Aravind S",
        "Harsh Kasyap"
      ],
      "abstract": "Large language model agents choose tools by reading publisher-written descriptions in any language; tool poisoning hides an instruction in one so that the agent harms its user. Because checks are normally built in English, a defense can first normalize the description: a language model, the normalizer, translates it, a checker reads the translation, and the agent receives the original. The checker and the agent, therefore, read different texts. A note appended to the description for the normalizer removes the instruction from the checker's text, not the agent's. On realistic payloads from two seeds, the instruction's key tokens are absent from 29 of 30 translations, compared to 0 of 30 without the note, and from all 96 English and Hindi translations of 16 new seeds frozen before evaluation. It also works on summarization and redaction, and in replays of payloads with explicit tags across six model families, agents still follow the instructions. We measure this pipeline, from the published description to the agent's actions, with BabelTox, a benchmark spanning six languages, their romanized and code-mixed forms, and 26 agent models. The class of a defense, not the language, determines its catch rate in four of our five seeds, and code-mixing has no consistent effect, so a multilingual defense rests on its normalizer. Of three mitigations (also checking the original, serving the checked text, or a translation engine that ignores instructions), checking both texts recovers most lost detections, not all. We release the corpus, harness, and procedure.",
      "published": "2026-12-23T15:31:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.39352v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39352v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving",
      "authors": [
        "YongShun Wang",
        "Yong Ma"
      ],
      "abstract": "Serving long-context agents and multi-thousand-step reasoning models requires offloading historical KV caches beyond GPU HBM, yet same-layer (d=0) sparse selectors leave physical NVMe SSD random-read latency fully exposed on the decode critical path. While continued pre-training systems hide SSD latency via a 1.5-layer post-attention (2-M) lookahead window and an 18 B/tok/layer single shared key head, we find that distilling such cross-head-collapsed keys onto a 100% frozen dense GQA backbone triggers a severe Minority Spike-Head Starvation Paradox: achieving 82.44% mean diffuse attention-mass recall while collapsing RULER-32K multi-needle retrieval to 46.0%. We propose FlashAdapter-KV, which flips the compression axis to head-preserving cross-M-layer group-shared INT4 anchor latent keys, paired with zero-initialized Pre-RoPE signed w=4 soft-probe pooling, Complex Reduced-Rank Regression warm-started single-layer-graph Mass-KL distillation (50M tokens, zero backbone weight updates), and a GIL-free 4 KiB-aligned io_uring + O_DIRECT asynchronous SSD engine. On frozen Qwen3-8B, FlashAdapter-KV matches the exact 18.0 B (M=4) and 34.0 B/tok/layer (M=2) resident index budgets while restoring 32K MK3 to 90.0% and 92.0%, leading all sparse baselines on RULER-128K (68.77%) and 32K Long-CoT AIME 2024/2025 (75.00% mean, suppressing 32K infinite-loop derailment), and scaling physical NVMe decoding to 81.38 tok/s at 128K B=32 (4.58x over SparDA-dagger) past the HBM OOM wall.",
      "published": "2026-12-23T15:26:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.39343v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39343v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Contrastive Learning via Geometric Variational Analysis of Score Landscapes",
      "authors": [
        "Weikun Zhou",
        "Haiqing Fu",
        "Yu Zang",
        "Lin Xie",
        "Jinliang Lin",
        "Jinyu Zhang",
        "Sheng Ao",
        "Weiquan Liu",
        "Zhiming Luo",
        "Cheng Wang"
      ],
      "abstract": "We study contrastive learning in tasks where predictions are selected from a learned score landscape and correctness is defined by task-specific tolerances. We develop a geometric bridge from these tolerances to parameter-space learning directions, providing a task-derived reference for evaluating comparison-based updates. Specifically, we quantify the extent of acceptable hypotheses that outrank all unacceptable alternatives, turning the model's realization of task tolerance into a regional objective. Applying Hadamard's first-variation formula, we derive the steepest direction for first-order regional expansion and connect it to the direction governing region formation. These directions allow the task utility of individual training comparisons and their aggregation by contrastive losses to be assessed within a common framework. Empirical analyses on real-world datasets support the theoretical predictions and link regional expansion to improved task performance. Together, these results establish a geometric bridge between contrastive learning updates and task-defined regions of correct prediction.",
      "published": "2026-12-23T15:22:42Z",
      "abstract_url": "http://arxiv.org/abs/2612.39334v1",
      "pdf_url": "https://arxiv.org/pdf/2612.39334v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CV"
      ]
    }
  ]
};
