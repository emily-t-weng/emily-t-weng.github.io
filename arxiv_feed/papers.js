const PAPERS_DATA = {
  "last_updated": "2026-12-23 05:42:42 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "VoxWM: A Self-Evolving Voxel World Model",
      "authors": [
        "Xingjian Tian",
        "Zhehan Tan",
        "Hongyi Chen",
        "Guohuan Xie",
        "Haoqin Zhang",
        "Xinhao Huang"
      ],
      "abstract": "Interactive world models struggle to combine unbounded spatial persistence, faithful editing, autonomous dynamics, and drift-free observation because existing video and coupled 3D-state pipelines entangle memory, physics, and appearance inside bounded rollouts. We introduce VoxWM (Self-Evolving Voxel World Model), a decoupled paradigm centered on an unbounded, explicit Global Voxel Map as the sole cross-module and cross-frame state interface. Deterministic external storage handles spatial addressing and user interaction exactly, while independent neural operators--communicating strictly via discrete voxel reads and writes--perform neighbor-conditioned spatial expansion (VoxGen), autonomous off-screen physical evolution with static-preservation gating (VoxEvolve), and stateless single-frame rendering (Vox2Pix). On closed-loop end-to-end benchmarks, VoxWM cuts long-horizon revisit LPIPS by 76%-81%, retains 100% of live structural edits after extended excursions, and improves off-screen dynamic evolution IoU by 3.4x-4.4x, with component benchmarks confirming strong evolution stability, coherent 3D completion, and drift-free rendering. These results highlight explicit external 3D state paired with modular neural operators as an effective, promising design for persistent, self-evolving world models.",
      "published": "2026-12-22T18:44:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.37697v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37697v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection",
      "authors": [
        "Ahmed Mujtaba",
        "Gleb Radchenko",
        "March Masana",
        "Radu Prodan"
      ],
      "abstract": "Federated distillation enables collaborative learning across heterogeneous client models by exchanging soft labels on a shared proxy dataset. Advanced methods employ density-ratio estimators to learn each client's data distribution and filter out-of-distribution (OOD) proxy samples, adding a distribution-learning stage whose cost grows from linear to cubic with the number of samples, overloading resource-constrained edge platforms. We propose Fed-OOD, which applies post-hoc OOD detection to proxy data, removing the distribution-learning stage and reducing the filtering overhead by reusing each client's own outputs. Across model initialization regimes and extreme data and model heterogeneity, Fed-OOD achieves the highest performance in 14 of 20 settings compared to baseline methods, while on-device profiling on an NVIDIA Jetson AGX Orin shows Fed-OOD filtering consumes substantially fewer computational resources than density-ratio estimators. Overall, our results demonstrate that Fed-OOD is a lightweight framework suitable for edge platforms and maintains competitive distillation performance across heterogeneous edge environments.",
      "published": "2026-12-22T18:26:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.37660v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37660v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.DC"
      ]
    },
    {
      "title": "About Them, Without Them: Understanding Third-Party Privacy in LLM-Based Conversational Agents",
      "authors": [
        "Dimitri Staufer",
        "Meira Gilbert",
        "Mareike Lisker",
        "Hadi Asghari",
        "Bettina Berendt",
        "Kirsten Morehouse"
      ],
      "abstract": "Interactions with conversational agents (CAs) built on large language models often reference people who did not submit the request and may not know the interaction took place. We call these people conversational third parties (CTPs). To enable the systematic study of how and why CTPs are referenced in messages to CAs, we introduce DRIP, a taxonomy that categorises CTP-related messages along four dimensions: Domain (the social context of the request, e.g., legal or financial), Referent (the kind of CTP discussed, e.g., named other), Identifiability (how readily the CTP can be identified, e.g., directly identifiable), and Purpose (what the CA is asked to do, e.g., edit or transform material). We develop a pipeline that screens messages for CTPs and annotates them along these dimensions. Applied to WildChat-4.8M, the pipeline classified 65% of screened messages (200,829 of 308,962) as involving CTPs and found more than 370,000 directly identifiable CTP referent annotations. DRIP subcategories co-varied: how and why CTPs are discussed often depends on the referent type (e.g., fictional character vs. named other). This co-variation points to cross-sections of DRIP that may pose a greater risk of privacy violations and other harms. To illustrate, we examine real WildChat messages from these cross-sections and show how targeted harm assessments could be conducted. Ultimately, we argue that evaluating and governing CAs requires looking beyond the user to the people who are discussed but absent, and that risk is concentrated in particular kinds of CTP references rather than spread evenly across them. DRIP offers a shared vocabulary for identifying those cases and directing safeguards toward them.",
      "published": "2026-12-22T18:20:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.37647v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37647v1",
      "categories": [
        "cs.CY",
        "cs.AI",
        "cs.CR",
        "cs.HC"
      ]
    },
    {
      "title": "RAP: Resolution-Aware World-Model Planning via Error-Guided Early Stopping",
      "authors": [
        "Bo Yan",
        "Qianhong Zhao",
        "Peng Wang",
        "Chen Chen",
        "Huiyuan Chen",
        "Song Wang"
      ],
      "abstract": "World-model planners choose a robot's actions by refining candidate action sequences over a fixed number of search rounds, and each round evaluates every candidate with the world model. However, additional rounds can keep lowering the predicted goal cost while the executed plan gets worse. Choosing the number of rounds for a new task is difficult, because tuning it requires success labels or scene resets, and stopping rules that monitor the predicted cost keep searching as long as that cost falls. Through theoretical analysis and controlled error injections, we show that prediction errors that persist across rounds repeatedly favor plans whose cost is underestimated, turning small predicted improvements into execution losses. Building on this analysis, we introduce Resolution-Aware Planning (RAP), which stops search once a round's predicted gain falls below an estimated cost resolution, the predicted-gain level at which the expected improvement in actual goal cost becomes zero. RAP estimates this resolution by scaling the typical cost prediction error of executed plans with a coefficient calibrated on other image-encoder families, and therefore requires no target-task success labels or scene resets. A complementary progress check limits the search when execution realizes little of the predicted progress. Experiments span four world models and two planners on manipulation tasks and recorded real-world navigation queries. Across 12 closed-loop budget tests, RAP uses 29% fewer world-model evaluations per decision on average, with success rates comparable to the default. On Meta-World Reach, RAP improves success by 15.5 percentage points while using 43% of the default model evaluations.",
      "published": "2026-12-22T18:09:15Z",
      "abstract_url": "http://arxiv.org/abs/2612.37619v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37619v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.CV",
        "cs.LG"
      ]
    },
    {
      "title": "AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference",
      "authors": [
        "Hung-Chun Lin",
        "Ching-Lun Tai",
        "Cheng-Yeh Chen",
        "Yuan-Hsiang Lu",
        "Raghupathy Sivakumar"
      ],
      "abstract": "Multi-agent large language model (LLM) systems frequently process messages generated by other agents. When agents share a model, the sender's key-value (KV) cache can be transferred to avoid redundant prefilling, but the imported cache is context-dependent and may not match the receiver's context. Moreover, the receiver may need only part of the message during decoding. KV handoff therefore poses two receiver-side resource decisions: where to spend recomputation and which transferred entries to keep in memory. We present AttuneKV, the first KV handoff method to study how to efficiently bring both receiver time to first token (TTFT) and memory below dense prefill. AttuneKV forwards only the first receiver-side token after the message, before any recomputation. Its layerwise attention ranks message positions for recomputation, while the attention-output change induced by removing each entry ranks positions for retention. The same observation supports both decisions without forwarding the incoming message positions for selection or maintaining a persistent KV reference pool. At 12,288 incoming tokens, AttuneKV achieves a 2.92x TTFT speedup over dense prefill, 1.45x over RelayCaching, and 1.12x over CacheBlend. It also reduces KV-handoff memory by 2.0x relative to dense prefill, CacheBlend, and RelayCaching (0.75 vs. 1.50 GiB of message KV), and it avoids the persistent anchor pool of KVCOMM, which occupies about 24 GiB. On a long-message workload of about 10K input tokens, it reaches 76.95% accuracy against 77.10% for dense prefill, and across math problem solving, broad-domain knowledge evaluation, and code generation, the largest drop relative to dense prefill is 3.56 pp.",
      "published": "2026-12-22T18:01:23Z",
      "abstract_url": "http://arxiv.org/abs/2612.37607v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37607v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Learning from Partially Corrected Labels: A Framework for Human-in-the-Loop Data Curation with Statistical Guarantees",
      "authors": [
        "Ren Yin",
        "Katsuhiko Ishiguro",
        "Masaharu Hirose",
        "Keita Higuchi"
      ],
      "abstract": "Large language models rely heavily on high-quality data, making annotation and curation central to their development. As models become more capable, curation is increasingly shifting from labeling from scratch toward reviewing, correcting, or rejecting existing outputs. These workflows naturally produce before/after correction records, a structure largely overlooked in conventional learning from noisy labels. We formalize this setting as \\emph{Learning from Partially Corrected Labels} (PCL), where every instance has a potentially noisy label and a subset additionally reveals its correction. We show that this additional observation fundamentally changes identifiability under instance-dependent label noise: while the noise process is generally non-identifiable from noisy labels alone, partial correction pairs make the underlying correction process identifiable under mild audit conditions. Building on this result, we develop a learning framework with finite-sample guarantees, yielding an $O(1/\\sqrt{n_e})$-type correction estimation rate under an additional estimation-rate condition. We evaluate PCL across image and text settings, including human-noise benchmarks and historical curation data, and further translate the approach into a real annotation pipeline through a prospective user study. Our results show that correction histories provide reusable supervision for improving downstream learning and data curation, suggesting a promising direction for future human-AI annotation systems.",
      "published": "2026-12-22T18:00:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.37605v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37605v1",
      "categories": [
        "cs.AI",
        "cs.HC"
      ]
    },
    {
      "title": "Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning",
      "authors": [
        "Shengda Fan",
        "Zihao Tang",
        "Shengze Huang",
        "Murong Ma",
        "Haizhen Huang",
        "Weiwei Deng",
        "Yeyun Gong",
        "Jian Jiao",
        "Yankai Lin"
      ],
      "abstract": "Training long-horizon large language model (LLM) agents with outcome-based reinforcement learning poses a credit-assignment challenge. GRPO assigns the same trajectory-level advantage to all actions, despite their different contributions to task success. Through a policy-gradient analysis, we identify two sources of mismatch between this trajectory-level advantage and the ideal action-specific credit: value shifts inherited from preceding history and stochasticity in subsequent interactions. Empirical analysis further reveals that sharp value changes are concentrated at a small fraction of actions. Motivated by these observations, we propose FocalRL, which tackles long-horizon credit assignment through local action repair. Specifically, an LLM-based locator first identifies consequential errors in failed trajectories and generates rubrics specifying the desired corrections. Then, we restore the interaction state before each identified error and sample bounded local continuations, which are evaluated against the repair rubrics. We combine these rubric-scored local groups with outcome-scored full-trajectory groups for policy optimization, providing targeted supervision that mitigates history value offsets and reduces the influence of downstream stochasticity. Experimental results show that FocalRL outperforms GRPO and most related methods under same rollout budget on representative agentic search and coding benchmarks, including BrowseComp, GAIA, and SWE-bench Verified. Notably, our deep research agent built on Qwen3.5-9B achieves 57.9% accuracy on BrowseComp, setting a new state-of-the-art among sub-10B models. Our code is available at https://github.com/microsoft/FocalRL.",
      "published": "2026-12-22T17:42:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.37570v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37570v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Value Anchored Reinforcement Learning in Many-Agent Systems",
      "authors": [
        "Bikramjit Banerjee",
        "Madan K. C"
      ],
      "abstract": "Mean-field RL and its variants have served as a foundation for scalable learning in many-agent systems. We note this approach has built-in assumptions of homogeneity (in the agents' knowledge of the joint action space) and that agents are able to observe the mean-field distribution. We propose a radically different approach--Value Anchored Master Equation-based modeling of joint actions (VAME)--that relaxes these assumptions. Instead of observing/estimating other agents' actions or the mean-fields directly, VAME agents estimate and track a latent representation of joint actions via particle filtering. To correct this estimation, VAME leverages the correlation between actions and rewards; agents observe the aggregate moments (mean and variance) of the MAS' rewards instead of joint actions, which does not require an assumption of homogeneity. We define a VAME-relevant solution concept--the moment matched Nash equilibrium (MMNE)--and prove its existence. We further prove that when restricted to mean-field games or decentralized mean-field games, MMNE coincides with the existing corresponding target concepts, viz., the classical mean-field Nash equilibrium (MFNE) and decentralized mean-field equilibrium (DMFE) respectively, under appropriate calibration assumptions. Experimental studies show VAME converging to similar-valued policies in self-play as the best-performing MFRL baseline methods. When the best learned policies are tested against other MFRL agents, we find statistically significant win-rate advantage for VAME in some cases but not others.",
      "published": "2026-12-22T17:32:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.37546v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37546v1",
      "categories": [
        "cs.MA",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "A Goal-Driven Agentic AI Framework for Autonomous Partial Wave Analysis",
      "authors": [
        "Benhou Xiang",
        "Shuangshi Fang",
        "Beijiang Liu"
      ],
      "abstract": "Partial wave analysis (PWA) is an essential tool in the study of hadron spectroscopy, enabling determinations of the quantum numbers, masses, widths, and couplings of hadron states by fitting coherent amplitude models to data. With increasing data statistics and model complexity, PWA becomes time-consuming and computationally demanding, posing a major challenge for conventional expert-driven analyses. We present \\texttt{Auto-PWA}, a goal-driven agentic AI framework in which a large language model (LLM) autonomously performs PWA through an iterative loop of model selection, fitting, and physics validation. A deterministic gate enforces the symmetries and conservation laws for each proposed model and supplies guidance from a knowledge base, while a persistent memory maintains the analysis status across successive rounds. In three blind truth level channels of increasing complexity, \\texttt{Auto-PWA} reconstructs the correct partial wave models from an empty configuration without human intervention. A controlled comparison shows that both the knowledge base guidance and the memory contribute to reliable autonomous model selection. \\texttt{Auto-PWA} thus bridges the capability gap between a general-purpose LLM and the specialised task of PWA, providing an approach to accelerating data analyses.",
      "published": "2026-12-22T17:20:34Z",
      "abstract_url": "http://arxiv.org/abs/2612.37520v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37520v1",
      "categories": [
        "cs.AI",
        "hep-ex"
      ]
    },
    {
      "title": "Which Weights Should Change, and by How Much? Machine Unlearning with Language Agents",
      "authors": [
        "Fabio Giampaolo",
        "Stefano Izzo",
        "Sara Amitrano",
        "Francesco Piccialli"
      ],
      "abstract": "How precisely can a language agent control a learned association once it has identified the relevant weights? In weight-space programming (WSP), language agents inspect and directly modify the parameters of neural networks to alter their behavior. While identifying which weights to change is central to this process, less is known about how agents determine the strength of an intervention. Machine unlearning offers a natural setting for studying this question, since removing the influence of some training examples may require preserving an association supported by others. By varying the removal request for the same network, we can examine how agents adapt their edits to the evidence that remains for the association, using retraining on the retained data as a behavioral reference. We trained six small MNIST classifiers to associate a visual pattern on handwritten threes with the label eight and asked four open-weight language models to remove the influence of either all or half of the mislabeled examples. Although all four agents independently identified the connections carrying the signal from the pattern, their edits brought predictions on marked threes closer to retraining in 46 of 47 cases for full removal but only 14 of 47 for partial removal in the initial study. Reconstructing the intermediate networks revealed that agents sometimes discarded better interventions as validation accuracy improved. In a separate experiment, calibrating the strength of the intervention using the retained training labels improved agreement with the matched retrained classifiers in all six networks, yet reproduced little of the difference in predictions between retained and excluded examples. Our findings suggest that locating the weights underlying a learned association and controlling how strongly it is expressed pose distinct challenges for language agents operating in weight space.",
      "published": "2026-12-22T17:14:07Z",
      "abstract_url": "http://arxiv.org/abs/2612.37502v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37502v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Catching Schemers in the Act: Training Online Monitors to Detect Covert Misalignment",
      "authors": [
        "Akshat Naik",
        "Thierry Blankenstein",
        "Aditya Sinha",
        "Rich Barton-Cooper",
        "Marius Hobbhahn"
      ],
      "abstract": "As LLM agents work longer with less supervision, oversight increasingly depends on monitors to detect scheming. Prior work typically employs scheming monitors that run asynchronously after the trajectory has completed, at which point harm may be irreversible. We build online black-box, action-only monitors that assess trajectories as they unfold. For this purpose, we construct a pipeline to augment datasets with per-step labels, and introduce timely metrics that credit a flag only while the harm can still be averted. Additionally, an online monitor must be accurate, cheap, and fast: prompted frontier monitors detect well but are costly and slow, while smaller prompted models are cheap but miss critical information. We train open-weight monitors, several of which are Pareto-optimal on both cost-performance and latency-performance curves. Under our approximate evaluation method, our trained Qwen3.8-27B outperforms GPT-5.6 Sol at $14\\times$ lower cost and half the latency, as well as Gemini 3.7 Flash and Claude Opus 4.8 at $2.7\\times$ and $28\\times$ lower cost and slightly lower latency. Only Gemini 3.1 Pro is marginally stronger, at $10\\times$ the cost and $2.6\\times$ the latency. We further analyze the relationship between the composition of the training mixture and OOD transfer, and find that many residual failures come from monitors misweighing evidence they have seen, rather than missing it. Together, our per-step labels, metrics, and trained monitors offer a practical recipe for low-cost, low-latency oversight of agents as they act.",
      "published": "2026-12-22T17:08:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.37493v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37493v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Visibility Patterns as a Source of Identifiability in Causal Representation Learning",
      "authors": [
        "Shang Gao",
        "Bernhard Sick"
      ],
      "abstract": "Partial observability can make a system's current state harder to estimate. Yet the pattern of partial observations can help identify the causal factors that make up that state. We show that changing which factors are measured together can make them individually identifiable even when each factor is measured just as often as before. We study a class of nonlinear systems in which each channel measures a known subset of factors. The channels sometimes cover the full state, and the noise terms are independent Gaussians given their scales. We characterize exactly which changes of coordinates preserve the distribution of two consecutive records. After normalization, factors can rotate freely within a group precisely when the same channels measure them and their noise variances agree at each step. Our method groups coordinates using paired observations, then uses one-step prediction errors to choose axes within each group. In Crossing-R, we use an instance mask to erase the cyclist from an image and train the decoder to reconstruct the result with the cyclist's coordinates masked. This concentrates speed information in the cyclist's group. We test speed edits separately in numerical simulations with linear dynamics. With either speed shocks or a speed-only sensor, axis selection reduces the median unintended change in other factors at the instant of the edit by about 85\\%. Across five Voronoi systems, changing which factors two images share at a fixed measurement budget raises median single-coordinate $R^2$ from 0.868 to 0.984, with little change in full-code $R^2$.",
      "published": "2026-12-22T16:51:00Z",
      "abstract_url": "http://arxiv.org/abs/2612.37461v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37461v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering",
      "authors": [
        "Antoine Honoré",
        "Mohamed Rahmouni",
        "Samuel Graepler",
        "Ruggero G. Bettinardi",
        "Ulysse Gimenez"
      ],
      "abstract": "Foundation models pretrained without labels on large EEG corpora promise representations that transfer to clinical tasks, where labeled recordings are scarce. Most of them are pretrained by masked reconstruction, which gives no explicit control over the structure of their embedding space. We introduce BioSerenity-H1, a family of EEG foundation models that adds an entropy-based clustering regularizer of the embeddings to masked reconstruction. The clustering loss treats each embedding as cluster assignment logits. It lowers the entropy of each assignment and raises the entropy of their batch mean. We pretrain four model sizes, from 7.1M to 109.2M parameters, on up to 36k hours of clinical and sleep EEG. The clustering loss is compared with an effective-rank regularizer and with reconstruction alone. Both regularizers raise the effective rank for a few percent of the compute cost. The clustering loss reorganizes the embedding space into many small, tight groups. It keeps more of the spectral content of the patches than the effective-rank regularizer. Probing on 13 downstream tasks shows that a regularized backbone is the best at every size. The gain of the clustering loss over reconstruction alone grows with model size, up to +0.024 AUPRC for our largest model. On 20 tasks of the NeuralBench benchmark, with its leaderboard protocol, our largest model has the best average rank of 19 models (4.8, against 5.5 for LaBraM). On the 7 clinical tasks, it is second to BioSerenity-E1. It ranks first on sleep staging.",
      "published": "2026-12-22T16:39:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.37439v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37439v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Experience-Guided Behavior Adaptation for Large Language Models",
      "authors": [
        "Iknoor Singh",
        "Harjot Singh",
        "Abhishek Tripathi",
        "Niresh Agarwal",
        "Murat Sensoy"
      ],
      "abstract": "Large language models (LLMs) cannot accumulate experience across interactions without parameter updates. Retrieval-augmented generation and memory-based approaches attempt to leverage past interactions but typically rely on semantic similarity alone and ignore whether experiences actually improve performance. We introduce an uncertainty-aware guidance framework that distills compact guidance from past failures and selects it via a contextual bandit formulation. Each guidance item maintains a Beta posterior over effectiveness, and Thompson sampling balances exploration and exploitation, allowing the model to downweight unhelpful guidance over time. Across benchmarks, our method corrects up to 69.5% of prior errors and improves Haiku 4.5 accuracy by up to 26%. Notably, guidance distilled from a weaker open-weight model (Qwen3 4B) transfers effectively to a stronger proprietary model (Haiku 4.5), demonstrating experience exchange across models in the context space.",
      "published": "2026-12-22T16:13:41Z",
      "abstract_url": "http://arxiv.org/abs/2612.37377v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37377v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Evolutionary-Potential-Aware Iterative Preference Learning for LLM-Based Automatic Heuristic Design",
      "authors": [
        "Jiawei Xu",
        "Zhuo-Yong Huang",
        "Feng-Feng Wei",
        "Wei-Neng Chen"
      ],
      "abstract": "Automatic Heuristic Design (AHD) uses large language models (LLMs) to construct heuristics for complex optimization problems. Existing LLM adaptation methods largely learn from the immediate performance of generated heuristics, overlooking the longer-term evolutionary potential revealed by their descendants. Search trees naturally preserve parent--descendant relationships and the outcomes of subsequent exploration, providing preference supervision. We propose an evolutionary-potential-aware iterative preference learning framework for LLM-based AHD that converts this information into search-feedback signals. After each MCTS expansion, newly observed descendants update the Evolutionary Potential Score (EPS) of their ancestors; pairwise order reversals in local rankings then yield search-feedback preference pairs. These pairs encode future search value and complement adjacent on-policy preferences for the immediate quality of newly generated candidates. We use both signals to fine-tune a local LLM through direct preference optimization. The updated LLM subsequently guides MCTS exploration, closing the iterative search--learning loop. With shared operator weights and a quantized 7B model, MCTS-EPPL achieves the best LLM-based AHD result in eight of nine ACO task--scale settings and converges rapidly across all four tasks. Code is available at https://github.com/xu-0502/MCTS-EPPL.",
      "published": "2026-12-22T15:48:24Z",
      "abstract_url": "http://arxiv.org/abs/2612.37335v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37335v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Recursive Label-Driven Retrieval for Multi-Hop Question Answering",
      "authors": [
        "Sara Mazaheri",
        "Ali Dadashzadeh",
        "Arash Niroomand Alankesh",
        "Renata Dividino"
      ],
      "abstract": "Multi-hop question answering requires retrieving and combining evidence that is distributed across multiple documents. Retrieval-augmented generation (RAG) can ground large language models (LLMs) in external evidence, but standard retrieval primarily ranks passages by semantic or lexical similarity to the original query. This can miss intermediate evidence whose relevance becomes apparent only after earlier retrieval steps. We propose REGLAR (Recursive Label-Driven Retrieval), a retrieval framework that progressively expands the retrieval space using entities extracted from the query and previously retrieved documents. Given a query, REGLAR first extracts query-relevant entities and retrieves documents whose labels match these entities. It then re-extracts entities from the retrieved evidence and uses the expanded entity set to guide subsequent retrieval rounds. We evaluate fixed recursion depths and a convergent variant that continues until no new labels are identified, allowing us to study the effect of recursive expansion on multi-hop evidence discovery. Experiments on 2WikiMultiHopQA, HotpotQA, and MuSiQue using GPT-4.1-mini show that recursive label-driven retrieval improves answer quality over non-recursive label retrieval, with the largest gains occurring from the initial recursive expansion. The convergent variant reaches 72.60% EM and 78.50% F1 on 2WikiMultiHopQA, while deeper fixed-depth expansion produces smaller and non-monotonic changes. Additional evaluation with Qwen3-8B as the reader shows that the gain from recursive expansion is not limited to a single reader model. The code, prompts, and implementation details are publicly available at https://github.com/mehrshaad/REGLAR.",
      "published": "2026-12-22T15:40:14Z",
      "abstract_url": "http://arxiv.org/abs/2612.37322v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37322v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "LLMs as Trustors: Trustworthiness Evaluation and Task Delegation in Large Language Models",
      "authors": [
        "Filippo Cantucci",
        "Rino Falcone"
      ],
      "abstract": "LLM-based agents increasingly act as trustors in hybrid multi-agent systems, delegating tasks to humans and other agents. According to the socio-cognitive model of trust, task delegation should depend on the trustee's competence and willingness, which form its trustworthiness, and on the adequacy of the context, which can affect delegation although it is not a characteristic of the trustee. We present two studies examining whether LLMs rely on these components when evaluating a trustee and when delegating a task, and whether they are also influenced by sociability, a social feature unrelated to the task. In Study~1, five LLMs evaluated the trustworthiness of a human trustee in written scenarios describing its competence, its willingness and the adequacy of the context, some of which included irrelevant evidence. The models also reported the evidence they relied on, the dimension to which they assigned each piece (competence, willingness or context adequacy) and its weight in the evaluation. In Study~2, they chose which of two trustees, differing in competence, willingness and sociability, should carry out a task. Study~1 showed that competence, willingness and context increased trustworthiness, with interdependent effects, even with irrelevant evidence. The models selected and classified the relevant evidence almost without error, and the balance of its weights was associated with the judgment. Study~2 showed that, in delegation, competence prevailed over willingness, whereas sociability affected the choice only between otherwise equivalent trustees. These results are a further step towards predictable and auditable task delegation in LLM-based agents.",
      "published": "2026-12-22T15:31:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.37295v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37295v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?",
      "authors": [
        "Chang Wu",
        "Junfeng Wu",
        "Hengrong Han",
        "Rui Zhang"
      ],
      "abstract": "A masked diffusion model can confidently restore its own bug after remasking. When does blocking that copy repair code, and when do local edits repay a shorter retry? Choosing positions before penalizing copies gives an exact switch threshold at commitment and tight bounds of $k+1$ parallel or $2^k$ sequential trajectories for $k$ sites ($2T$ when penalty coupling shifts one target's priority over $T$ rounds). The parallel bound yields a tuning-free, one-pass two-site fallback evaluated through extraction, public (Base), and augmented (Strict) tests on MBPP and HumanEval across LLaDA, Dream, and Dream-Coder (seven to eight billion parameters). At known sites, 203 of 204 Strict gains come from Strict-passing patches (15 problems), and margins separate problems rather than masks within a problem. At original widths, our 32-call fallback beats full retries by +3.24 pp on instruction models and +4.87 pp on Dream-Coder, with no clear shift when doubling steps. Under compact retries, non-diagnostic gains span 4 problems with zero reranking headroom, and confidence remasking helps Dream-Coder mainly on empty edit lists. Auditing learned remasking (RemeDi) shows copy inertia persists after training (0.10%-0.14% flip rates), pointing DLM repair toward breaking copy lock-in and expanding candidate coverage.",
      "published": "2026-12-22T15:30:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.37294v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37294v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "When World Models Stall: Execution-Conditioned Planning in Latent Space",
      "authors": [
        "Chen Lin",
        "Hongwei Wang",
        "Yiyang Tu",
        "Jiacheng Zhou",
        "Shuangkang Fang",
        "Bin Li"
      ],
      "abstract": "Latent world models can plan directly from image goals, yet their objective remains Markovian and memoryless: it measures only the predicted distance to the goal and keeps no record of what the controller has already tried. When model mismatch, non-convex latent geometry, or multi-branch scale asymmetries prevent a plan from making progress, replanning from nearly the same state minimizes the same cost and reproduces the failed actions, trapping the active controller in a closed-loop limit cycle we call a stall. We propose Execution-Conditioned Planning (ECP), a framework that turns an episode's own execution history into a corrective planning signal. ECP detects stalls by comparing recent latent movement with remaining goal distance. It remembers stalled states to discourage revisits without penalizing the goal, and temporarily increases the weight of unfinished proprioceptive goal components. Inspired by DART and ACT, we pair noisy, interaction-biased training data with sustained planning corrections at inference. ECP adds no learned parameters, acts entirely through the existing action optimizer, and applies to both frozen and online-adapted world models. On PushObj, success rises from 43.7% to 72.3% (+28.6 points) with a frozen ResNet world model, surpassing online-adapting AdaJEPA (69.4%). With AdaJEPA, success reaches 77.7%. On PushT, we achieve 63.7% mean success across six visual shifts, 7.4 points above the strongest baseline. ECP improves Maze navigation without regressions and reduces Rope Chamfer distance by 30.2% with DINO-WM.",
      "published": "2026-12-22T14:46:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.37206v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37206v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent",
      "authors": [
        "Yufei Chen",
        "Yukun Zhao",
        "Lingyong Yan",
        "Shuaiqiang Wang",
        "Dawei Yin",
        "Pengjie Ren",
        "Zhumin Chen",
        "Maarten de Rijke",
        "Zhaochun Ren"
      ],
      "abstract": "On long-horizon tasks, large language model (LLM) agents solve complex workflows across many turns, but high inference latency and cost motivate transferring this capability from large models to smaller models. On-policy distillation (OPD) performs well in this setting by feeding a student's context to a teacher for dense token-level supervision. OPD faces two limitations: (i) unconditional alignment with the teacher restricts exploration and copies redundant habits; and (ii) forward teacher distributions from the student's partial context can be inaccurate and propagate errors during on-policy training. To address both issues, we propose hindsight-informed on-policy distillation (HI-OPD), which pairs standard OPD supervision as an imitation term with calibrated turn-level hindsight credit from the teacher based on the complete trajectory and outcome as a progress term and balances them through a dynamic imitation weight. In the early stage of training, the imitation term dominates so the student improves by imitating the teacher; as the student grows stronger and samples effective actions more frequently, the imitation weight reduces imitation and the progress term takes the lead. Building on the more reliable supervision provided by the teacher from complete trajectory information, the dynamic imitation weight of HI-OPD improves the student's basic capability while preserving its own exploration space. Across Qwen3-0.6B, 1.7B, and 4B on ALFWorld, WebShop, and ScienceWorld, HI-OPD outperforms reinforcement learning (RL) and OPD baselines overall and surpasses the 30B teacher across all three benchmarks at 4B. Ablations and analyses further verify its effectiveness.",
      "published": "2026-12-22T14:41:12Z",
      "abstract_url": "http://arxiv.org/abs/2612.37194v1",
      "pdf_url": "https://arxiv.org/pdf/2612.37194v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    }
  ]
};
