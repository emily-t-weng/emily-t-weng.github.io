const PAPERS_DATA = {
  "last_updated": "2027-01-01 06:21:57 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning",
      "authors": [
        "Oliver Zahn"
      ],
      "abstract": "Frontier models meet long inputs by widening the context window. Complementary learning systems theory predicts that a transformer alone is incomplete: like a neocortex without a hippocampus, one substrate cannot serve both fast episodic recall and slow generalization. In Sapience, a replaceable transformer reader works beside a persistent, versioned store that keeps what it has read, records which facts replaced which, selects the few facts each question needs and supplies weight-update material. The theory is an analogy for testable predictions, with no anatomical claim. With the reader fixed, ~700 tokens from the store instead of a ~959K-token raw window lift 3-hop accuracy from 34.4% to 66.7%, mostly through fact extraction at ingest (all extracted facts: 67.8%; BM25+dense over them: 60.0%, 3 draws, n.s. vs the store). On one benchmark selection holds ~82% from 2M to 1B tokens (3 seeds at 2M-10M, n=100/scale/seed). The store's record of which value replaced which beats naive relevance retrieval by +40.4pp on real Wikipedia revision histories. In an internally pre-registered design, replay from the store (phase-1 training rows verbatim) cuts forgetting in two-phase LoRA of <=8B models by 47.0pp without hurting acquisition (+6.7pp; 97.5% lower bound +0.3pp paired, -0.2pp independent; post hoc 5pp margin). Generic replay keeps stale values (14/81 superseded probes). Current-only replay cut it to 0/81, unlike a volume-matched control (13.6%). On 11 retrieval-class tasks of RULER 128K, selection ties full-context reading with one matched reader and leads on the full response with a second (+3.9 pts, 95% CI [+1.6, +6.2]). The architecture also predicts where memory should not help or should stay off, both confirmed by the in-window tie and a lesion study in which all six brain-inspired memory features always on cost up to 47.2pp of P@1, while per-query routing gains 13-31pp.",
      "published": "2026-12-31T18:45:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.51130v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51130v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models",
      "authors": [
        "Ciem Cornelissen",
        "Sam Leroux",
        "Pieter Simoens"
      ],
      "abstract": "World models that plan from images usually need an action label for every step of every episode. LaFreeWM needs labels for only a few: it trains a compact encoder and latent dynamics model end to end on unlabeled video and learns real actions afterwards. An inverse model names the change between two frames with a discrete code, which takes the place of the action and teaches the encoder to keep track of the agent. With labels for 1% of the episodes, LaFreeWM solves 75% of planning tasks across four benchmarks. The LeWM baseline, trained on labeled episodes alone, reaches 64 to 66%, even with all episodes labeled. On PushT, where the agent is small, LaFreeWM more than doubles its success. When every episode has its own background photo, such models learn the photo instead of the agent, and planning fails. A second label-free target, the visible change between two frames, fixes this: on three benchmarks, average success returns close to the level without photos. The model is as compact as LeWM and plans at least 70 times faster than DINO-WM.",
      "published": "2026-12-31T18:42:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.51122v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51122v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning",
      "authors": [
        "Zixiang Xu",
        "Yuyang Peng",
        "Chenxiao Yu",
        "Jiate Li",
        "Yue Zhao"
      ],
      "abstract": "State tracking asks a model to answer questions about the state that a sequence of updates produces. A multimodal large language model can answer such a question correctly under two orders of the same updates even when the relative likelihood of the correct answer differs between them, which accuracy does not reveal. We introduce final-state sufficiency as a requirement on state tracking: once the final state is reached, the answer distribution depends on that state alone. We also introduce a controlled test using matched histories that add the same two edges to a graph in opposite orders while keeping the final graph, question, candidate answers, and input modality fixed. We measure the correct-answer margin, the advantage in log-likelihood of the correct answer over the strongest other candidate answer. From its change when updates are reversed, we subtract that for a matched control, a question of the same type about a property the updates leave unchanged. When the update histories result in the complete graph on four nodes, all seven models we tested violate final-state sufficiency because their margins depend on the update order. For Qwen3-VL-8B and Gemma-4-12B, the two models analyzed in detail, accuracy is perfect under both orders in four of the eight combinations of model, question type, and input modality. In three of the four, the correct-answer margin still depends on the order. For Gemma-4-12B, this dependence extends to larger graphs across four non-complete graph families. In an interpretability analysis of both models, activation patching replaces the hidden state at the final prompt token with that from the other history. It transfers 80 to 96 percent of the order effect from one history to the other. Evaluations of state tracking should therefore compare the correct-answer margin across orders that reach the same state, even when accuracy is perfect.",
      "published": "2026-12-31T18:41:19Z",
      "abstract_url": "http://arxiv.org/abs/2612.51117v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51117v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Modeling Longitudinal Patient States with an EHR World Model",
      "authors": [
        "Zikun Wan",
        "Pengcheng Qiu",
        "Jiaen You",
        "Hanyong Sun",
        "Yanfeng Wang",
        "Ya Zhang",
        "Weidi Xie",
        "Taihua Yang",
        "Chaoyi Wu"
      ],
      "abstract": "Medical world models offer a framework for representing evolving patient states and anticipating future clinical outcomes. Longitudinal electronic health records (EHRs) provide a rich foundation for this goal, but their long, irregular event sequences and heterogeneous measurements complicate patient-state modeling. Here we introduce EHR-State, an EHR world model with more than 1B parameters that learns transferable patient-state representations from longitudinal clinical event sequences. EHR-State combines a semantics-aware event tokenizer with a causal Transformer to integrate longitudinal interventions and observations into a latent patient state. We train the model on MIMIC-IV and eICU in two stages, starting with self-supervised trajectory modeling and followed by multitask predictive learning. We evaluate EHR-State on 150 clinical tasks across five data sources with linear probing. EHR-State achieves the highest AUROC on 110 tasks (73.3%) and matches or comes within 0.05 AUROC of the best comparator on 141 tasks (94.0%). It leads in clinical outcome prediction in both MIMIC-IV and eICU and in predicting subsequent clinical measurements during routine monitoring and after medication administration in MIMIC-IV. The learned representations also generalize to three external settings, achieving a mean AUROC of 0.739 across 14 EHRSHOT tasks (vs. 0.683), 0.805 across 19 pediatric liver transplant markers (vs. 0.773), and 0.691 for serious adverse event prediction across nine oncology trials (vs. 0.684), each compared with the second-best model.",
      "published": "2026-12-31T18:39:54Z",
      "abstract_url": "http://arxiv.org/abs/2612.51114v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51114v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading",
      "authors": [
        "Ziyang Xu",
        "Haitian Zhong",
        "Hao Zhou",
        "Hao Qin",
        "Chenhan Jin",
        "Shengze Xu",
        "Tieyong Zeng"
      ],
      "abstract": "Outcome-supervised reinforcement learning with verifiable rewards (RLVR) improves reasoning without critics, yet uniform credit fails under perturbed premises by conflating prompt-coupled steps with boilerplate and triggering negative-sample entropy explosion, while chain-of-thought (CoT) grading risks obfuscation. We make two intertwined contributions. First, we prove the Zero-Reward-Free-Bias Theorem: under outcome-independent rewards, sign symmetry is necessary and sufficient for conditional advantage neutrality and gives zero expected pre-optimizer on-policy gradient (off-policy PPO clipping breaks it), exposing 150x/158x asymmetric noise KL blowups across two families. Second, we introduce sign-symmetric frozen-reference perturbation credit (instantiated with premise edits as Premise-Lift RLVR) via one frozen-reference pass on an unlabelled edit (zero CoT grading, rollouts, or extra weights). Across 44 runs on four 4B-8B models, Premise-Lift yields replicated Qwen3-8B gains (+6.4 pp vs. Dr.GRPO; beating GRPO and all controls) and strong Qwen3-4B gains vs. Dr.GRPO (+13.4 pp; directional vs. GRPO), with modest gains on Llama-3.1-8B/Qwen2.5-7B. Even meaning-preserving edits capture the bulk gain (+7.4 pp); semantic flips and frozen anchoring add directional gains.",
      "published": "2026-12-31T18:39:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.51113v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51113v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory",
      "authors": [
        "Oliver Zahn"
      ],
      "abstract": "A deployed language model stays fixed, whereas the libraries and facts it was trained on continue to change. We ask what continued training from a store of versioned facts must contain for a model to retain prior knowledge, to learn that a fact has changed, and to apply the change. In our tests, retaining prior knowledge was the most tractable requirement. When replay covered the earlier facts, forgetting fell from 50 to 94% without replay to 4 to 18% with it, on every base we tried from 7B to a 397B mixture-of-experts model (in these runs replay repeats the phase-1 training rows verbatim). On one instrument, rows rendered from the store's current facts through unseen templates held forgetting within a pre-registered 5-point margin of kept-row replay (5.0% against 3.1%) and returned the old value on 4% of changed facts against 26% when superseded rows stayed in replay. Learning a change proved harder. For renamed APIs, omitting the old name from replay did not teach the new one, so it took a stated correction. The model learned whatever pairing was written (deliberately wrong ones included) in the direction written. Trained models ranked the new call first far more often than they wrote it, so applying the change proved harder still. Of the interventions tested, only procedural code examples raised the executable pass rate, which stayed at 7 to 17% on synthesis tasks. Reading the store at question time matched or exceeded the trained weights on a 31-night stream of Wikidata edits, and a shared store carried two simulated contributors' repairs to tasks that needed both. A trained adapter did better on other contributors' single facts (95.1% against 86.9%) and on supersession probes when the store served only current rows (17 against 8 of 35). The update experiments use Llama-3.1-8B and Qwen2.5-7B at 4 bits with LoRA, pre-registered protocols and a deterministic scorer.",
      "published": "2026-12-31T18:36:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.51103v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51103v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Understanding the Principles and Techniques of Efficient LLM Inference",
      "authors": [
        "Zhenyu Wang",
        "Shahriar Nirjon"
      ],
      "abstract": "On the same phone, a language model can process a prompt faster on the GPU and generate subsequent tokens faster on the CPU. On a server, batch size offers a way to balance aggregate throughput and responsiveness for individual users. We analyze how computation and memory traffic shape large language model (LLM) inference on CPUs, GPUs, and heterogeneous systems. Our analysis establishes a handoff threshold below which switching processors between prefill and decoding reduces end-to-end latency. For a fixed output length and a handoff delay that grows linearly with prompt length, we identify the range of prompt lengths that favor switching. We further bound the additional latency due to output length prediction errors and characterize when the selected execution strategy remains optimal. To assess the sensitivity of these decisions to throughput uncertainty, we derive a worst-case handoff threshold under bounded variations. Applying this analysis to published measurements across 20 model--device configurations, we find that 19 have a positive handoff threshold under nominal conditions, with 16 retaining a positive threshold under hypothetical throughput variations of $\\pm 5\\%$. We connect these analytical insights to inference techniques including weight representation, compute kernels, memory management, speculative decoding, and scheduling. Comparisons within published studies illustrate the role of numerical precision in processor selection, the influence of kernel design on the benefits of key--value (KV) cache compression, and the ability of chunked prefill to balance first-token and inter-token latency.",
      "published": "2026-12-31T18:28:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.51084v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51084v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Fighting Goodhart's Law: Measuring Generalization Surprise in AI",
      "authors": [
        "Lexin Zhou",
        "Michel Liao",
        "Ruiyu Wang",
        "Kaiqu Liang",
        "Boyi Wei",
        "Zeyu Shen",
        "Wenhao Chai",
        "James Zhang",
        "Luxi He",
        "Hayoung Jung",
        "Siji Chen",
        "Bo Peng",
        "Narutatsu Ri",
        "Chenyue Li",
        "Kylie Zhang",
        "Zirui Cheng",
        "Joie Zhang",
        "Zhuofu Chen",
        "Zhifei Li",
        "Jiashi Yin",
        "Ethan Kim",
        "Chengyue Zhang",
        "Kincaid MacDonald",
        "Nimra Nadeem",
        "Patty Liu",
        "Naicheng He",
        "Sunny Yu",
        "Kei Yasoda",
        "Kai Yamagami",
        "Blossom Metevier",
        "Chung Peng Lee",
        "Dominik Stammbach",
        "Thomas L. Griffiths",
        "Peter Henderson"
      ],
      "abstract": "AI evaluation shapes users', researchers', and policymakers' expectations of AI systems, yet the evaluation literature often overlooks evaluating AI systems' difficult-to-predict generalization. To address this, we introduce generalization surprise, a metric approximating how surprised people would be by an AI system's performance on a new problem, given reported evaluation results. Using a model of human expectations, we evaluate five families of AI systems on a new suite of 81 diverse benchmarks, GeneralBench, and demonstrate our metric's useful properties. First, generalization surprise can identify AI systems that generalize better than others, even if they appear indistinguishable based on standard benchmark scores. Second, our metric can penalize inflated performance that cannot generalize (e.g., reward hacking, overfitting to the test set). Third, generalization surprise provides a scalable approach to identifying surprising failure patterns. We create SurpriseBench, a collection of problems on which frontier AI systems score at most 22% and fail in ways not apparent from frontier evaluations. Fourth, our metric exposes gaps in frontier model cards and identifies improvements to reduce surprise. We hope these contributions advance the frontier of AI evaluation toward generalized AI systems that match human expectations.",
      "published": "2026-12-31T18:16:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.51058v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51058v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "When Does Prediction Help Planning? A Survey of World Models for Language Agents",
      "authors": [
        "Tusher Bhomik",
        "Soumik Bhattacharjee"
      ],
      "abstract": "Language agents use world models to anticipate the consequences of actions, plan, and learn policies. It remains unclear how reliably predictive fidelity guides model selection. We classify 126 studies by world model construction, utilization, and application domain. We examine prediction metrics and conduct an exploratory synthesis of 1,431 pairwise comparisons from 41 studies. After excluding pairs in which exactly one variant is the study's proposed method, we find that predictive fidelity and downstream performance favor the same variant in 75% of untied comparisons on average across 26 studies (95% CI: 66-84%). Mean concordance falls to 70% when averaged over eligible metric combinations. For prediction gaps below ten percentage points, it is 57% across 17 studies (95% CI: 45-69%). In a separate analysis of 14 studies with at least three eligible variants, selecting the variant with the best prediction score identifies the best-performing variant in 46% of cases, compared with 26% under random selection. Drawing on these findings and intervention studies, we propose four hypotheses about when forecasts improve decisions and six recommendations for evaluation and reporting. The results suggest that model selection should account for which prediction errors change the agent's actions and how those changes affect downstream performance.",
      "published": "2026-12-31T17:53:49Z",
      "abstract_url": "http://arxiv.org/abs/2612.51004v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51004v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents",
      "authors": [
        "Haoran Luo",
        "Yifan Zhu",
        "Mohan Zhu",
        "Kaiwen Xue",
        "Fangyu Hao",
        "Yu Feng",
        "Luu Anh Tuan"
      ],
      "abstract": "Long-term memory lets a frozen large language model (LLM) agent answer from experience beyond its context window, which is increasingly omni-modal: text, images, audio and video. Agent memory has grown from flat stores to hypergraphs and from text to all modalities, yet hypergraph memories index only text, while all-modal ones stay flat or pairwise. This leaves three challenges: modality collapse in storage, the modality gap in recall, and repetition and revision in update. To address them, we propose SuperMem, an omni-native super-hypergraph memory that binds each unit's text and native media in one first-level hyperedge and nests units into second-level episode hyperedges, with no extra LLM call. Its joint cross-modal recall credits each modality only above its own per-query median and delivers whole units with raw media, while conservative consolidation merges repeats and supersedes revisions without deleting any unit. On nine text, multimodal and omni-modal benchmarks, SuperMem has the best average against 13 memory baselines on each of three frozen backbones, with a mean margin of 9.5 points over the strongest. Our software and data are publicly available at https://github.com/LHRLAB/SuperMem.",
      "published": "2026-12-31T17:52:14Z",
      "abstract_url": "http://arxiv.org/abs/2612.51000v1",
      "pdf_url": "https://arxiv.org/pdf/2612.51000v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning",
      "authors": [
        "Haoran Luo",
        "Shangyang Wu",
        "Ziyue Zhu",
        "Qika Lin",
        "Jiapu Wang",
        "Siqiang Luo",
        "Luu Anh Tuan"
      ],
      "abstract": "Omni-modal agents answer questions from text corpora, knowledge bases, long documents and audio-video streams, reading their evidence natively as pixels, pages, frames and sound. Existing methods improve what such agents look at with active perception and reinforcement learning (RL) and what they keep with context compaction, but still face challenges in window saturation before the call budget, evidence lost to compaction, and credit assignment across folds. To address these challenges, we propose OmniPlex-RL, a native omni-modal agent trained by single-rollout RL. It introduces segments that compact the context before the context window fills, stores each observation in an omni-modal hypergraph memory with the call that re-opens its raw media, and trains each segment as its own sample under a per-modality moving batch baseline. On twelve text, multimodal and omni-modal benchmarks, five of them held out of training, OmniPlex-RL leads on all twelve with 27.0 average F1, outperforming the strongest of eight baselines by 4.5 F1 points. Our software and data are publicly available at https://github.com/LHRLAB/OmniPlex-RL.",
      "published": "2026-12-31T17:49:27Z",
      "abstract_url": "http://arxiv.org/abs/2612.50992v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50992v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement",
      "authors": [
        "Zeyi Chen",
        "Enqi Cai",
        "Weifan Yu",
        "Zihan Ding",
        "Lejun Zhang",
        "Xianyang Liu",
        "Zihan Guo",
        "Fan Yang",
        "Qian Feng",
        "Guanchu Wang",
        "Guang Chen",
        "Weinan Zhang",
        "Xia Hu",
        "Shangding Gu"
      ],
      "abstract": "Autonomous model training offers a promising path toward recursive self-improvement (RSI). As agents train stronger models, the training pipelines behind them become the foundation for subsequent rounds, carrying forward any unnoticed faults. Does optimizing for model performance also lead agents to correct faults in the training pipelines they inherit? We introduce \\textbf{Robust-RSI}, a benchmark comprising 116 executable training environments across four post-training paradigms. Agents take over existing training pipelines without knowing whether or where they contain faults. Alongside model performance, we independently track which faults are repaired or introduced throughout optimization. Across three agent systems, we find that self-improvement does not reliably lead to self-correction. On pipelines with ten injected faults, increasing the trial budget from zero to ten raises the mean held-out score by 14.9 points but lowers the repair rate from 89.5\\% to 75.3\\%. Over half of the faults left unrepaired at submission were already fixed in earlier trials, only to be lost later in the search. Even when agents select higher-scoring models, they discard valid repairs and retain newly introduced faults. Evaluating progress toward robust RSI therefore requires looking beyond model scores to whether agents actually correct the training pipelines they pass on.",
      "published": "2026-12-31T17:40:15Z",
      "abstract_url": "http://arxiv.org/abs/2612.50976v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50976v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Decision Boundaries and Selective Risk in Reasoning Verification",
      "authors": [
        "Haitian Zhong",
        "Ziyang Xu"
      ],
      "abstract": "A reasoning verifier may confidently reject a correct proof even when it ranks every correct proof above every flawed one. We study policies that defer verdicts nearest a score threshold and trust both tails. Moving the threshold changes which verdicts are wrong and when errors enter the risk-coverage curve. At a smooth Bayes crossing, the direct penalty in area under this curve (AURC) is cubic in the displacement. Under stronger regularity, reordering has a linear effect whenever the two tails differ in weighted Bayes error. Reordering accounts for 79.5%--98.3% of the observed AURC reduction from fitting outcome verifiers on two model families. The initial comparison with process verifiers found no AURC gap large enough to declare a winner. Training on 1,024 PRM800K traces raises minimum-step AUROC by +0.1402 on Gemma and +0.0118 on Qwen. Even then, fitting the cut reduces selective risk in both families. Reordering accounts for most of the estimated gain, although only Qwen's interval excludes an equal split. Adding log length lowers accuracy on both.",
      "published": "2026-12-31T17:38:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.50972v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50972v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving",
      "authors": [
        "Johnson Umeike",
        "Lindsey Song",
        "Shubh Sharma",
        "Bahar Asgari"
      ],
      "abstract": "Attention-FFN disaggregation (AFD) serves mixture-of-experts (MoE) models by partitioning attention and feed-forward network (FFN) execution onto separate GPU pools. In every MoE layer, activations traverse the network to the FFN pool, and expert outputs return. Most prior activation-compression schemes either compress only the forward path or enforce a single static precision. Both approaches forfeit latency savings for two reasons: first, the forward and return directions exhibit asymmetric tolerance to quantization error; second, boundary payload sizes fluctuate by up to 32$\\times$ between decode-only steps and mixed steps. We present Tangra, an AFD serving system that dynamically selects boundary precision per direction and per serving step. Tangra comprises Riptide, a bidirectional boundary codec, and an online, step-bucketed rate controller. Riptide independently configures forward and return precisions, fuses attention-side encoding and decoding into existing residual-addition and RMSNorm kernels, and applies a Hadamard rotation whose inverse is folded into the FFN input weights once at load time, enabling per-step precision switching with no measurable overhead. During serving, the rate controller profiles latency per step bucket and selects precision pairs that minimize latency within a user-specified quality budget. Fixed-precision Riptide reduces median time per output token (TPOT) by up to 2.2$\\times$ and increases output-token throughput by up to 2.03$\\times$ relative to BF16, with no statistically significant degradation in end-to-end accuracy in most settings. Compared to DeepEP's forward-only FP8 codec, Riptide reduces median TPOT by up to 1.42$\\times$ at 8 bits and 1.76$\\times$ at 6 bits. On a production conversation trace with DS-MoE-16B, the rate controller stays within 4% of the latency of fixed 6-bit transfers while reducing calibrated quality cost by 7.8$\\times$.",
      "published": "2026-12-31T17:30:56Z",
      "abstract_url": "http://arxiv.org/abs/2612.50965v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50965v1",
      "categories": [
        "cs.DC",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity",
      "authors": [
        "Haitian Zhong",
        "Ziyang Xu"
      ],
      "abstract": "How far can early measurements predict reasoning accuracy? We evaluate 48,000 native thinking outputs from two Qwen checkpoints on MATH and GSM8K, with 500 questions per task and 3 seeds. With four short anchors in this setting, sigmoids outperform flat tails on MATH and logit gives the lowest mean error on GSM8K. We fit curves on short prefixes and test them on longer prefixes of the same questions. We rescore the same traces at each token cap. Without intervention, doubling the cap from 4096 to 8192 raises strict accuracy by 22.3 to 29.8 percentage points. At 4096, closing unfinished blocks and prompting for an answer adds 33.5 to 65.0 points over unassisted readout. On MBPP, changing how a sandbox treats self-tests reverses the sign of a budget gain on identical programs.",
      "published": "2026-12-31T17:11:41Z",
      "abstract_url": "http://arxiv.org/abs/2612.50924v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50924v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "More Than Meets the Eye: Measuring Logical Reasoning Beyond a Single Accuracy",
      "authors": [
        "Xingyi Li",
        "MarkX Qian",
        "Yiran Wang",
        "Junfeng Yan",
        "Biao Wu",
        "Yiheng Li",
        "Jin Jiang",
        "Wenhao Wang"
      ],
      "abstract": "An increasing number of large language models (LLMs) have achieved high accuracy on existing logical reasoning benchmarks, demonstrating impressive performance. However, producing the correct answer does not necessarily imply that a model can reliably identify and respond to the logical relations underlying a problem. Recent studies have highlighted the limitations of using overall accuracy as the primary measure of logical reasoning ability and have turned to examining models' reasoning behavior. In this work, we introduce ReliLogic, a behavioral reliability evaluation framework based on propositional-logic entailment questions. The framework consists of a Representation Set containing four logically equivalent forms and an Intervention Set constructed through logic-preserving and logic-altering interventions. Beyond final accuracy, ReliLogic evaluates cross-representation reliability, selective logical responsiveness, and instance-level prediction stability, providing a more comprehensive characterization of logical reasoning ability from the perspective of model behavior. We conduct a series of evaluations across 74 language-model configurations and uncover multiple failure modes that are not reflected by accuracy alone.",
      "published": "2026-12-31T17:05:00Z",
      "abstract_url": "http://arxiv.org/abs/2612.50908v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50908v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs",
      "authors": [
        "Dang Huynh",
        "Minh Khau",
        "Thanh Le",
        "Bac Le"
      ],
      "abstract": "Temporal knowledge graphs have tremendous potential for applications, yet the approaches taken to perform link prediction on them continue to suffer from either degrading performance at distant timesteps for history-based interaction forecasting methods or ineffectiveness against over-squashed neighbors for reinforcement learning-based path reasoning algorithms, let alone the temporal embeddings, which are incapable of extrapolation beyond training timestamps. As an effort to tackle the extrapolative link prediction with generalization capability and efficient neighborhood handling, we present CAPRE, or Counterfactual-Augmented Path-based Reasoning for Extrapolation, a methodological framework built upon path-based reasoning to ensure extrapolative prediction while also sampling negative counterfactuals to help the scoring network distinguish paths of true positives against highly similar negatives. The proposed method also demonstrates generalizability with increasing performance at future timestamps, beyond the training's temporal cutoff, in stark contrast with most of the advanced extrapolation models. Extensive benchmarks on GDELT and ICEWS reveal CAPRE surpasses state-of-the-art methods by over 10% in MRR and Hits@1 and 8% in Hits@3. Temporal evaluations further confirm high extrapolation capability, aligning with design goals and enabling future improvements.",
      "published": "2026-12-31T16:55:19Z",
      "abstract_url": "http://arxiv.org/abs/2612.50890v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50890v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Splice: Vision-Language Models Share Perception, Not Reasoning",
      "authors": [
        "Qiang Zhou",
        "Heng Zhang",
        "Jingtong Hu"
      ],
      "abstract": "Independently trained vision-language models (VLMs) come to represent the world alike, but similarity does not say whether one model can continue a computation that another has begun. We test this on video question answering with closed-form linear maps alone: a source VLM watches the video, and a frozen target from another family answers without seeing a pixel. A target accepts the source's hidden state anywhere in the first third of its depth, but the third that follows, where it relates the frames to one another, it has to compute for itself. Splice therefore stops the source after a third of its layers, maps one hidden state into the target, and lets the target run the rest. With Splice and sources from four families, an 8B target keeps 79-97% of the gain it gets from watching the video itself on VSI-Bench and RoboMME; prior closed-form transfer of its key-value cache, layer by layer, keeps 34-72%. One 2B source serves four targets from three families, up to 32B, and three answer as well as when they watch the video themselves. The target sets where the models meet and the source sets how much is kept; neither similarity nor predictability marks the boundary. With the source's state, the target even answers questions that the source itself gets wrong. VLMs thus share what they perceive, up to a linear map, but not the computation that follows: a small model can watch once, and larger models from other families can think.",
      "published": "2026-12-31T16:44:38Z",
      "abstract_url": "http://arxiv.org/abs/2612.50862v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50862v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG",
        "cs.RO"
      ]
    },
    {
      "title": "Robustness from Execution Structure in Learning-Augmented Non-Clairvoyant Scheduling",
      "authors": [
        "Meiqi Tu",
        "Anbang Liu",
        "Max Z. J. Shen"
      ],
      "abstract": "Learning-augmented non-clairvoyant scheduling uses machine-learned predictions to reduce completion times, yet prior work analyzes consistency and robustness one algorithm at a time. We shift the analysis to \\emph{execution structure}, characterizing the performance guarantees implied directly by observable constraints on service allocation, independently of how predictions are trained or updated. For single-machine total weighted completion time, we introduce the \\emph{service envelope}, which bounds each job's weight-normalized service within a factor $β\\ge 1$ of the least-served unfinished job. On every weighted instance, we determine the exact minimum and supremum cost over all non-idling executions respecting this envelope, proving a sharp uniform worst-case ratio of $2\\sqrtβ$. Holding $β$ fixed, we compare nested floor-boost classes that allow repeated versus single exclusive priority grants per job. Repeated boosts retain the $2\\sqrtβ$ ratio, whereas one boost preserves the minimum cost on every instance while strictly lowering the worst-case ratio for all $β>1$. We characterize this improvement exactly, tightening the single-signal algorithm's robustness bound from $1+β$ to an exact ratio asymptotic to $2\\sqrtβ$, and show that both class bounds are saturated by causal rules. Experiments on Alibaba PAI and Google Borg traces confirm that the envelope shields against misaligned ML forecasts while separating worst-case structural guarantees from average-case cost.",
      "published": "2026-12-31T15:59:46Z",
      "abstract_url": "http://arxiv.org/abs/2612.50772v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50772v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Beyond First-Success Stopping: Unbiased Estimation of Pass@k Curves",
      "authors": [
        "Jinchen Guan",
        "Kangcheng Deng"
      ],
      "abstract": "Repeated sampling can substantially improve the performance of large language models on reasoning and coding tasks. Measuring these gains through the pass@k curve can require millions of generations. Extrapolating from a fitted distribution risks bias. Stopping at the first success preserves unbiasedness but exhausts the budget for every unsolved problem. Can we stop some of these runs early without biasing any point on the curve? We introduce SeqPass, which can continue beyond the first success or stop before observing one. Our Endpoint Coverage theorem gives a sufficient condition for unbiased estimation even when some first-success times are unobservable. The guarantee holds for every problem and every k up to a prescribed horizon, regardless of the prior used to allocate attempts. We quantify how sampling after success reduces variance and derive a sharp variance lower bound for nonnegative unbiased estimates when successes are rare. We replay 25.3 million attempts from 58 public pools. Our uniform-prior policy (U4) rarely stops early on failures alone. At matched expected attempt budgets, it reduces curve RMSE by a median of 64.6% over a capped dynamic beta-binomial baseline.",
      "published": "2026-12-31T15:32:53Z",
      "abstract_url": "http://arxiv.org/abs/2612.50708v1",
      "pdf_url": "https://arxiv.org/pdf/2612.50708v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    }
  ]
};
