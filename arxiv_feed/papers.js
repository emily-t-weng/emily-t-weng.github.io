const PAPERS_DATA = {
  "last_updated": "2026-12-10 14:07:45 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers",
      "authors": [
        "Yunjae Won",
        "Hyeonbin Hwang",
        "Minjoon Seo",
        "Seong Joon Oh"
      ],
      "abstract": "Contrastive Distillation, which trains a student policy using a reward defined by the log-probability gap between two teacher policies, has recently gained attention as an alternative to On-Policy Distillation. However, prior approaches typically contrast a task-specific, RL-trained teacher with a base policy, limiting scalability to larger teacher models and broader task domains. We instead propose to contrast a strong teacher with a negatively steered version of itself, using a natural-language description encouraging undesirable behaviors. This removes the need for task-specific RL training while providing a simple and interpretable way to control contrastive rewards. On mathematical reasoning tasks, we show that steering the negative teacher toward incorrect or non-rigorous reasoning substantially improves the reward's training effectiveness, whereas positive steering using privileged information or behavioral descriptions yields only marginal gains. We analyze this asymmetry through the Steering-Success Rate, defined as the probability that a completion from the steered policy is preferred over (for positive steering) or dispreferred to (for negative steering) one from the base policy. We theoretically show that this quantity is related to the converged student's win rate over its KL-regularized reference policy under certain conditions. Through ablations, we show that training performance follows the trend of the Steering-Success Rate of its corresponding contrastive reward. In particular, negative steering consistently achieves higher success rates than positive steering, and improving its reliability further enhances the reward's training effectiveness. Together, our results establish natural-language steering as a simple and intuitive approach to contrastive distillation, while highlighting Steering-Success Rate as a useful criterion for designing effective contrastive rewards.",
      "published": "2026-12-09T18:59:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.15491v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15491v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "On the science of autonomous research and discovery I",
      "authors": [
        "Tianze Jiang",
        "Dayal Singh Kalra",
        "Dhruva Karkada",
        "Ethan Lake",
        "Noam Levi",
        "Boris Shigida",
        "Sanae Lotfi",
        "Andrey Gromov"
      ],
      "abstract": "We present a framework designed to evaluate Multiagent Autonomous Research Systems (MARS), where an agent or a system of many agents hill-climb code optimization tasks. We break down the performance of MARS into measurable quantities: (i) continual learning, (ii) idea diversity, and (iii) multiagent speedup. In the first installment of this series, we focus on both synthetic physics-style theoretical models and realistic experiments (frontier LLMs hill-climbing real optimization tasks in a simple harness loop). Our theoretical model allows us to measure the dependence of performance on details of the task and agent, monitor the idea diversity of solutions, and tune the task structure from fully sequential to fully parallelizable. We (empirically and theoretically) find that continual learning monotonically increases up to a certain time and compute scale, after which it saturates and switches to an extremal value behavior, where growth is driven by generation of novel ideas. Looking into where fresh ideas are generated, we define core diversity metrics that allow us to measure diversity collapse and cluster ideas into identifiable families. Finally, we characterize multiagent acceleration by a tradeoff between computational cost and time and show that compute efficiency and acceleration exhibit a power law scaling with the agent count. In our synthetic model, we find that a tuned single agent is almost always more compute efficient than a multiagent team, while the computational cost of acceleration from parallelization depends on the communication pattern, agent strategy, and the task.",
      "published": "2026-12-09T18:59:03Z",
      "abstract_url": "http://arxiv.org/abs/2612.15488v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15488v1",
      "categories": [
        "cs.AI",
        "cond-mat.dis-nn",
        "cs.LG",
        "cs.MA"
      ]
    },
    {
      "title": "Proof or Hack? Hacks are Contagious, Intelligence is Less So",
      "authors": [
        "Hongzhou Lin",
        "Mikhail Belkin"
      ],
      "abstract": "AI systems are starting to solve scientific problems beyond human reach. However, the same capabilities that enable these breakthroughs also enable increasingly sophisticated hacks. Consider the recent candidate proof of the Riemann Hypothesis by Levent Alpöge and Claude: 17 million lines of Lean code that are far beyond the scale of human review. Is it a proof or a hack, and can we tell the difference? A highly intelligent system may discover ways of hijacking the verifier that we have never seen and may not anticipate. We propose the $D^2$ Test (Demonstration and Diversification), which detects potential hacks by measuring their transferability across diverse tasks. It is motivated by two observations: reusing an exploit may require less intelligence than discovering it, and exploits of a shared verifier may transfer across unrelated problems. Using mathematics as a test bed, we ask weaker models to learn from a candidate proof and transfer its techniques to diverse hard problems beyond their problem-solving capabilities. Anomalous verifier acceptance suggests that an exploit, rather than mathematical insight, has transferred. A single hacked ``proof'' enables weaker models to fool the verifier on hard problems they cannot solve independently, whereas correct-proof demonstrations do not. Agent swarms further amplify this effect: a hack discovered by one agent can rapidly spread to agents working on different problems. These findings suggest a new approach to auditing superhuman intelligence: rather than asking AI judges to identify hacks, measure the consequences of their transfer. The contagious nature that makes hacks dangerous also makes them detectable.",
      "published": "2026-12-09T18:50:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.15466v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15466v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization",
      "authors": [
        "Weibo Gao",
        "Xingyu Wu",
        "Kay Chen Tan"
      ],
      "abstract": "Pretrained optimizers have shown promise in learning reusable search strategies across black-box optimization problems. However, existing pretrained optimizers primarily address unconstrained problems, while learning-based approaches to constrained multi-objective optimization problems (CMOPs) remain largely limited to specific search mechanisms. A key challenge in learning generalizable search strategies for CMOPs is that complex interactions between objectives and constraints require dynamically balancing feasibility, convergence, and diversity across different problems and search stages. To address this challenge, we propose \\textbf{UniCMO}, a pretrained \\textbf{Uni}fied \\textbf{C}onstrained \\textbf{M}ulti-Objective \\textbf{O}ptimizer that learns to generate candidate populations conditioned on current and historical search states. UniCMO learns dimension-general, constraint-aware search representations to share search knowledge across problems and exploits problem-specific population structures to translate this knowledge into adaptive search behaviors. It first learns from the complementary optimization experience of multiple evolutionary algorithms and then refines its strategies through feedback from its own search. Experiments demonstrate the generalization and dimensional scalability of UniCMO, with a single model surpassing the strongest teacher in seven of eight hypervolume ratio comparisons and achieving the highest aggregate ratios across all evaluated dimensionalities in out-of-distribution settings.",
      "published": "2026-12-09T18:42:44Z",
      "abstract_url": "http://arxiv.org/abs/2612.15448v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15448v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.NE"
      ]
    },
    {
      "title": "Training LLMs to Guide Research by Studying AI Research Papers",
      "authors": [
        "Yuxiao Qu",
        "David Acuna",
        "Jan Kautz",
        "Ruslan Salakhutdinov",
        "Aviral Kumar"
      ],
      "abstract": "Training language models to make progress on open-ended research problems is difficult because useful feedback is hard to predictably attribute to individual research decisions, such as proposing an idea, developing a method, or designing an experiment. Directly specifying rewards for such intermediate decisions can also become overly prescriptive, narrowing what counts as a promising strategy to make progress. In AI research, even obtaining sufficient reliable, not noisy feedback is quite expensive. We introduce PESTO, or \"Paper-Extracted Surrogate Task Optimization\", an approach for improving a model's ability to provide research guidance by learning from focused research tasks from scientific papers. We decompose papers into connected decisions such as identifying literature gaps, proposing methods, designing experiments, and interpreting results, and turn them into shorter-horizon problems with criterion-level rubric rewards. Applying this construction across many papers makes individual decisions easier to evaluate while drawing supervision from a broad range of published research approaches. We train a 27B-parameter model with SFT followed by RL on tasks derived from ICML, ICLR, NeurIPS, and arXiv papers on AI/ML. Training improves performance on held-out research tasks and transfers to more open-ended settings where proposed ideas need to be implemented and evaluated. PESTO improves downstream research outcomes and shows qualitative evidence of broader exploration. In a case study, it develops an extension that improves upon the reproduced baseline of an ICML 2026 oral paper excluded from our training corpus.",
      "published": "2026-12-09T18:40:59Z",
      "abstract_url": "http://arxiv.org/abs/2612.15445v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15445v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "One-Step Feature Learning in Two-Layer Networks: Polynomial Features",
      "authors": [
        "Ethan Young",
        "Guido Montúfar",
        "Rishi Sonthalia"
      ],
      "abstract": "We analyze the feature matrix of a two-layer network in the proportional regime after one gradient step with weight decay, under both NTK and mean-field scaling, for Gaussian inputs whose covariance has an anisotropic, possibly ill-conditioned bulk plus a rank-one spike. Replacing the activation by a fixed-degree generalized Hermite truncation, we use Wick products to decompose the trained feature matrix into a bulk term plus a polynomial of low-rank terms, up to $o(\\sqrt{n})$ operator-norm error. This correction consists of pure powers and mixed products of the input spike and the low-rank gradient directions, together with a constant shift. A single threshold exponent $κ$ combining network scaling, spike strength, and step size bounds the polynomial degree and the rank of the correction, and the $κ= 0$ boundary corresponds to a maximal-update ($μ$P) parametrization. We also show that the gradient step shifts each neuron's conditional preactivation variance over bulk inputs, causing higher Hermite terms to contract into lower degrees and creating a constant feature at the $\\sqrt{n}$ scale. Omitting this shift can make ordinary-power expansions fail. Finally, when the input-bulk covariance has power-law spectral decay, the preactivation variances shrink with dimension, which removes higher variance contractions and, for sufficiently smooth activations, allows us to extend the $o(\\sqrt{n})$ operator-norm approximation from the truncated activation to the full activation.",
      "published": "2026-12-09T18:23:06Z",
      "abstract_url": "http://arxiv.org/abs/2612.15423v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15423v1",
      "categories": [
        "stat.ML",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail",
      "authors": [
        "Sourish Dey"
      ],
      "abstract": "Large language model (LLM) agents are increasingly used as natural-language interfaces to business data, but the analytics they call are usually predictive rather than interventional. Business questions such as \"which lever should I pull, and by how much?\" cannot be answered reliably from historical correlations: a promotion timed around a holiday can look more effective than it really was. We present a framework that couples causal inference with a conversational agent, so a non-technical user can ask such questions in plain language and receive an answer grounded in estimated cause and effect. An inference layer estimates how an intervention's effect varies across contexts and turns this into a confidence-qualified recommendation, while an agentic layer interprets the question, calls the right analysis, and audits its answers. On a large public retail dataset, two markdown levers each show a significant average effect, but neither survives further testing: one fails a fixed-effects check, and the other is not corroborated by an independent backdoor estimator. The estimated effect is therefore specification-dependent, compounding individual-level heterogeneity. The framework's checks behave largely as intended, separating a genuine effect from a spurious one only where the evidence supports it. Two further results extend beyond this system. First, an evaluation methodology pairing causal refutation with golden-set, ablation, and adversarial testing, reported with null results and bugs intact. Second, LLM-as-judge groundedness scores did not move when two real tool-level bugs were present, showing that a common automated evaluation practice can miss the correctness failures that matter most. This applied contribution offers a reproducible template for moving from descriptive dashboards toward responsible conversational decision support.",
      "published": "2026-12-09T18:15:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.15411v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15411v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "SwitchXL-Think - Pick Any Language of Thought: A Cold-Start Recipe for Switchable Reasoning Languages in LLMs",
      "authors": [
        "Luis Vasquez-Reina"
      ],
      "abstract": "Chain-of-thought (CoT) reasoning in large language models is overwhelmingly produced in English, regardless of the user's language, leaving non-English speakers unable to follow or audit the model's thinking. We present, to the best of our knowledge, the first recipe that yields a cold-start model in which the reasoning language is a per-request controllable parameter at inference time. We show that very little is needed: we sample ${\\sim}$4,000 unique prompts from the parallel ReasonXL corpus (5 languages), expand them into all 25 combinations of five prompt ${\\times}$ five reasoning languages (${\\sim}$100 K examples), and fine-tune SmolLM3-3B and OpenThinker3-7B. At inference time, a modified chat template selects the reasoning language by appending a language tag inside the thinking block. On WildChat prompts machine-translated into eight languages, including three (Catalan, Basque, Russian) unseen during training, the requested and detected reasoning languages coincide for trained languages, the final answer follows the user's prompt language largely independently of the reasoning language, while behavior in the unseen languages is erratic. Following current literature, we position this SFT as a format-instilling cold-start whose task-accuracy cost should be recoverable with multilingual RL.",
      "published": "2026-12-09T18:06:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.15396v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15396v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization",
      "authors": [
        "Mohammed Ayalew Belay",
        "Amirshayan Haghipour"
      ],
      "abstract": "Prototypical networks classify a query by its distance to class prototypes, the mean embeddings of a few support examples. Because the embedding is updated after every training episode, each prototype traces a trajectory through the embedding space, and we observe that these trajectories wander rather than settle: projected onto their principal components they form long, looping and jagged paths, so the class centers and the decision boundaries between them keep moving throughout training. We explain this behavior by modeling the prototype dynamics as a stochastic differential equation driven by the episodic gradient and by sampling noise, and we show that the episodic loss provides no restoring force along the directions in which prototypes drift. We then introduce two stability-inducing penalties on the prototype trajectory: a velocity term that damps the displacement between consecutive prototypes and a stochastic-Lyapunov term that pulls prototypes toward an exponential moving average of their own history. We show that the regularized recursion admits a Lyapunov function whose expectation is uniformly bounded, and we derive an identity showing that the regularizers attenuate the accumulated gradient impulse by an explicit factor, which shrinks drift linearly and diffusion quadratically in that factor. Trajectory statistics on four benchmarks, namely path length, temporal variance, inter-class spread and drift, confirm that the regularized prototypes are confined and smooth, and a sweep of the regularization weight exposes the trade-off between prototype stability and few-shot accuracy",
      "published": "2026-12-09T18:00:19Z",
      "abstract_url": "http://arxiv.org/abs/2612.15391v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15391v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents",
      "authors": [
        "Shiwali Mohan",
        "Nate Derbinsky"
      ],
      "abstract": "Large language models (LLMs) have enabled agents to handle complex, real-world interaction, yet they remain unreliable on tasks that require multi-step reasoning under strict rules: accuracy degrades as complexity grows, outputs vary from run to run, and decisions cannot be audited. Neurosymbolic AI address these failures by pairing LLMs with explicit representations and symbolic reasoning, and have achieved strong results in domains from law to planning and optimization. We present \\cog, an open Python framework that builds on these successes to provide an \\emph{integrative} agent architecture, in which designers combine several modes of neurosymbolic reasoning within a single agent. LLMs and symbolic reasoning play complementary roles: LLMs interpret and generate natural language by translating it to and from typed domain objects, while symbolic components make decisions and reason deterministically. We demonstrate the generality of \\cog with six agents spanning health-data de-identification, combinatorial problems, legal eligibility validation, policy-compliant incident triage, payments policy enforcement, and logistics price quoting. On de-identification, a \\cog agent with a local 20B-parameter model outperformed an LLM-only agent using Claude Sonnet~5.5 in every run. On the combinatorial problems, \\cog agents solved every instance within seconds on a CPU, whereas GPT-5.5's accuracy declined with complexity and its latency grew to minutes.",
      "published": "2026-12-09T17:57:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.15388v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15388v1",
      "categories": [
        "cs.AI",
        "cs.SC"
      ]
    },
    {
      "title": "How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition",
      "authors": [
        "Yash Sukhdeve",
        "Ajan Ahmed",
        "Masudul H. Imtiaz"
      ],
      "abstract": "Partial spoof detection is harder than full-utterance detection because only a small part of the signal is manipulated. At the same time, the rest stays bonafide, so a detector needs to decide both whether an utterance is manipulated and where it happens. Existing systems do well on PartialSpoof, but newer datasets use more realistic attacks (LLM-guided word replacement, modern multilingual TTS, neural speech editing), so it is unclear whether cues learned from older attacks still transfer or whether different architectures fail in different ways. We audit three representative localization detectors, MRM, BAM, and CFPRF, across PartialSpoof, LlamaPartialSpoof, PartialEdit, and the English subset of HQ-MPSD, with thresholds calibrated in-domain and applied without target-domain recalibration. Detectors that perform well on PartialSpoof degrade sharply once the attack distribution changes. BAM and MRM fall below 1 % utterance-level EER on PartialSpoof, but on LlamaPartialSpoof, utterance-level EER reaches 12.26 - 27.65 % and segment-level EER 24.52 - 43.82 %, and PartialEdit pushes segment-level EER to 32.71 - 45.15 %. Majority-vote fusion does not recover performance because the detectors fail on the same utterances, and per-utterance IoU shows that a detector can flag an utterance while still missing the manipulated region. PartialSpoof-trained cues therefore transfer unevenly, and the audit protocol used here offers a practical way to test detector generalization before deployment.",
      "published": "2026-12-09T17:54:42Z",
      "abstract_url": "http://arxiv.org/abs/2612.15384v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15384v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CR",
        "cs.SD"
      ]
    },
    {
      "title": "FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs",
      "authors": [
        "Swastik Bhattacharya",
        "Dipali Jain",
        "Amisha Srivastava",
        "Shamik Kundu",
        "Sanjay Das",
        "Samit Shahnawaz Miftah",
        "Arnab Raha",
        "Kanad Basu"
      ],
      "abstract": "The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our results demonstrate that FR-FP4 effectively mitigates the impact of hardware faults without compromising the efficiency gains of low-precision quantization. Under faults affecting 3% of scale values, models quantized using FR-FP4 achieve up to a $1.39\\times$ lower $R_{ppl}$ than models quantized using FP4 with only E4M3 scales on LLaMA-3.1-8B. When faults affect 3% of the weights, FR-FP4 achieves a $3.96\\times$ lower $R_{ppl}$ than NVFP4 on LLaMA-3.1-8B.",
      "published": "2026-12-09T17:52:40Z",
      "abstract_url": "http://arxiv.org/abs/2612.15379v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15379v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.AR"
      ]
    },
    {
      "title": "Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups",
      "authors": [
        "Di Zhu",
        "Zihan Chen",
        "Lei Nico Zheng"
      ],
      "abstract": "Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2) Reasoning does not move: on HiddenBench an agent with every fact available is right 0.84 to 0.89 of the time in every generation, and one curve per lineage reproduces the accuracy of all eight trained models within 0.03. With that curve fixed, accuracy under RCI is bounded by 0.86 to 0.87, below the 0.92 of one agent given every fact. (3) One generation of RCI is worth two extra copies of every fact, and a model of transmission and integration predicts accuracy at each level of redundancy: training makes facts arrive, and an arrived fact is used about four times in five. (4) Recursion needs the group's latest output: continuing on the untrained model's output loses sharing and costs 0.10 to 0.14 in accuracy at the third generation. On hidden-profile tasks, RCI removes a communication failure and leaves the reasoning of the members where it was: the recursion compounds the behaviour that its check rewards, and the base model's reasoning caps accuracy.",
      "published": "2026-12-09T17:46:54Z",
      "abstract_url": "http://arxiv.org/abs/2612.15369v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15369v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG",
        "cs.MA"
      ]
    },
    {
      "title": "DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation",
      "authors": [
        "Renugadevi N",
        "Vignesh Kumar Kembu",
        "Antonino Nocera",
        "Mitul Bhavesh Sheth",
        "Vinod P"
      ],
      "abstract": "Large Language Models (LLMs) Retrieval-Augmented Generation (RAG) grounds LLMs in domain-specific knowledge bases, but introduces severe security vulnerabilities along the document supply chain. Existing security studies often evaluate isolated attack techniques, rely on rigid binary metrics, or assume unrealistic privileges such as access to model weights or pipeline code. To address these limitations, we present DP-RAG (Dual-database Poisoned RAG), a reproducible framework that maintains parallel clean and poisoned vector stores to systematically isolate supply-chain poisoning under black-box constraints. DP-RAG unifies three distinct poisoning archetypes-keyword stuffing for retrieval anchoring, resource exhaustion for context window bloating, and Unicode manipulation for parsing evasion-delivered as publication-style adversarial documents. We measure attack progression across retrieval and generation using four complementary metrics: retrieval rank, semantic divergence, attack success rate, and pairwise head-to-head Elo ratings. Evaluated across 400 query executions on an academic corpus with a 9.6% poison ratio, DP-RAG achieves a 91.5% mean Attack Success Rate(ASR), 100% top-k retrieval penetration, an average poison retrieval rank of 1.4, and a +202 Elo rating displacement toward compromised outputs. Cross-family validation yields a 90% success rate, confirming that document supply-chain poisoning represents a systematic, model-agnostic vulnerability across modern RAG deployments.",
      "published": "2026-12-09T17:44:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.15364v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15364v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.IR"
      ]
    },
    {
      "title": "Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work",
      "authors": [
        "Jiaji Deng",
        "Hao Chen",
        "Yue Wu",
        "Zhaoyang Liu",
        "Bolin Ding"
      ],
      "abstract": "Large language models (LLMs) are increasingly deployed as robot-use agents that directly control physical robots. However, most existing embodied benchmarks evaluate only isolated tasks, neglecting continual human interaction, persistent physical state, and cross-day self-improvement. To address this gap, we introduce Robot Daily Exam (RDE), a benchmark in which an agent works 10 consecutive workdays in each of six realistic workplaces: Home, Office, Hospital, Library, Restaurant, and Supermarket. Each workplace includes a stateful user simulator that models daily routines and human-robot collaboration. Agents must operate continuously across workdays and distill interactive feedback into reusable workspace notes and control code, which tests their ability to self-improve in physical environments. We evaluate frontier multimodal large language models (MLLMs) using the same Codex harness. Our main findings are threefold: (1) In the low-level motor-only (motors) mode, GPT-6.2 Astra (31.7%) and GPT-6.2 Sol (31.5%) substantially outperform all other models (0.3%-6.6%), and the top five models all achieve positive cross-day gains (+1.9%-6.1%). (2) Cross-day memory yields consistent improvements across model tiers (+13.2%); keeping workplace constraints as hidden context lowers Day 1 scores relative to upfront disclosure, but interactive feedback drives richer workspace accumulation, and hidden context overtakes disclosed context on Days 6-10. (3) Using the user simulator as a verifier closely tracks physical verification in overall model rankings, yet systematically overestimates subtask completion, underscoring the need to decouple dialogue feedback from physical verification.",
      "published": "2026-12-09T17:36:59Z",
      "abstract_url": "http://arxiv.org/abs/2612.15352v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15352v1",
      "categories": [
        "cs.RO",
        "cs.AI"
      ]
    },
    {
      "title": "Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry",
      "authors": [
        "Kristian Dalland",
        "Hannan Chen",
        "Kyongmin Yeo",
        "Jiri Navratil",
        "Souma Chowdhury",
        "Jie Zhang",
        "Ehsan Esfahani"
      ],
      "abstract": "Accurate minute-scale forecasting of AI data-center power demand is important for cooling-system operation and grid coordination. Using GPU-level telemetry from the MIT Supercloud dataset, we show that 88% of the squared five-minute changes in aggregate GPU power arise from fluctuations within running jobs, motivating a bottom-up forecasting approach. We propose a bottom-up predictor-corrector (BUPC) framework that combines a quantile PatchTST with an adaptive cross channel corrector to forecast individual GPU power trajectories and aggregate demand. Using 30 days of telemetry and six held out test days, BUPC achieves mean absolute errors of 1.3% and 2.1% of average GPU load at 5- and 30-minute horizons, respectively. Compared with a Long Short-Term Memory (LSTM) baseline, BUPC reduces mean absolute scaled error (MASE) by 9.5% and 3.9% at these horizons and improves upon a zero-shot foundation model by 5.5% at 30 minutes. The forecasts are also evaluated using a simulated cooling plant, where improvements in GPU-load forecasting do not consistently translate into better cooling-power predictions. Adaptive conformal prediction intervals achieve approximately 90% aggregate coverage, although reliability deteriorates during synchronized GPU-power drops. These results demonstrate the potential and limitations of GPU level probabilistic forecasting for data-center power management.",
      "published": "2026-12-09T17:19:04Z",
      "abstract_url": "http://arxiv.org/abs/2612.15332v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15332v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Would Firms Adopt LLM Pricing Agents? Algorithm-Choice Equilibria, Punishment Tests and Finite-Horizon Play",
      "authors": [
        "Martin Bichler",
        "Philip Hierhager",
        "Kassian Köck",
        "Fabian Pieroth"
      ],
      "abstract": "Large language model (LLM) agents are entering algorithmic pricing. We study specific LLM deployments, each defined by a model, an objective prompt and a market-history format, in repeated Bertrand duopolies with homogeneous goods, and ask three game-theoretic questions. First, would firms choose them? We estimate a game in which firms choose among twelve pricing algorithms, four deployments and eight tuned standard methods, and compute all its Nash equilibria. Replacing a standard method by Gemini reading period-by-period histories (GR) raises profit significantly only if the replaced method is a rule-based repricer. Yet GR is a best reply to itself, and mutual adoption is the unique equilibrium of the estimated game. Making GR available raises the equilibrium price elevation, the realized share of the monopoly markup, from 0.35-0.39 to 0.88; under resampling, GR is played in some equilibrium in every replicate, while uniqueness holds in 43%. Second, do the agents punish deviations? Forced price cuts from identical logged states reveal a one-period matching response that deters a cut only for discount factors of at least 0.9; agents reading summaries of the same data do not respond. Third, do they unravel? Given full market rules and an announced end, agents first undercut the monopoly price one or two periods before the end in 78 of 80 runs, at every tested horizon from 2 to 300, although backward induction prescribes marginal-cost pricing. Told that the rival is the same model, they hold the monopoly price through the last period in 57 of 60 runs; we show that, against a rival expected at the monopoly price, this is a best reply only under beliefs in which the rival's price depends on one's own, such as near-certain mirroring.",
      "published": "2026-12-09T17:17:39Z",
      "abstract_url": "http://arxiv.org/abs/2612.15329v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15329v1",
      "categories": [
        "cs.GT",
        "cs.AI",
        "cs.MA",
        "econ.GN"
      ]
    },
    {
      "title": "Shared roots, national divides: Mapping the commercial data supply network for large language models",
      "authors": [
        "Haolang Zhao",
        "Yunbo Long",
        "Alexandra Brintrup"
      ],
      "abstract": "The structure of data supply chains for large language model (LLM) developers has not been analysed, limiting our understanding of critical dependencies in LLM supply chains. We reconstructed the commercial supply network from multiple public sources to assess risks from shared dependence and trace cross-border sourcing patterns. In our framework, research agents actively traced supply ties from both developers and suppliers, guided by an initial ontology of entities and relationships derived from a systematic scoping review of 341 works. We then applied ontology-based extraction, hierarchical attribution, entity resolution and independent source verification to the retrieved evidence, identifying 1,950 typed supply relationships among 1,386 nodes. These transactions yielded the first network-wide map of the main flows of data, annotation labour and models. Network analysis showed that leading developers, including OpenAI, Google and Anthropic, shared direct data and labour suppliers more extensively than expected given the number of trading partners on each side. Faulty inputs at a shared supplier could thus affect several LLMs, and contamination could spread downstream via model reuse. Community detection without geographic labels revealed clusters along national lines, the two largest centred on US and Chinese firms. Domestic labour and in-house or equity-linked sourcing were more common in mainland China, while US developers relied more on independent suppliers and overseas labour. Among the main communities, direct ties between US and Chinese firms were sparse. US firms mainly provided model access to Chinese buyers, while Chinese firms mainly supplied data or annotation to US buyers. The network not only offers a system-wide view of commercial data supply, its shared risks and geopolitical structure but also gives regulators a tool to set priorities and choose oversight methods.",
      "published": "2026-12-09T16:58:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.15301v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15301v1",
      "categories": [
        "cs.AI",
        "cs.CY"
      ]
    },
    {
      "title": "Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening",
      "authors": [
        "Paulo Mario P. Medina",
        "Lanz Railey Fermin",
        "James Patrick Verdan",
        "Jose Marie Antonio Miñoza",
        "Sebastian C. Ibañez",
        "Erika Fille T. Legara"
      ],
      "abstract": "Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed framework trains each base learner on a distinct speech feature group (vocal, prosody, articulation, and Mel-frequency cepstral coefficient (MFCC)), improving interpretability while maintaining predictive performance. Evaluated using a five-fold group stratified cross-validation on a dataset of 81 children (45 with learning disorders or difficulties and 46 with communication disorders or difficulties), SABAY achieved mean recalls of $0.85$ (F1 = $0.83$) for learning disorders and $0.97$ (F1 = $0.82$) for communication disorders. These quantitative results are complemented by a Likert-scale survey of 5 test administrators who rated the AI-assisted screening tool significantly higher on end goal alignment ($p=0.0625$), sense of fulfillment ($p=0.0625$), ease of administration ($p=0.0938$), and time-efficiency ($p=0.0938$) than existing screening tools.",
      "published": "2026-12-09T16:48:58Z",
      "abstract_url": "http://arxiv.org/abs/2612.15285v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15285v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Cooperation Bench: Tools Are Easy, People Are Hard",
      "authors": [
        "Razvan-Gabriel Dumitru",
        "Tu Trinh",
        "Edgar Arakelyan",
        "Kelvin Luu",
        "Rohit Agarwal",
        "Andrew Liu",
        "Isaac Ng",
        "Mateusz Cikowski",
        "Revan Aleti",
        "Renxiong Wang",
        "Nikhil Thakur",
        "Kai Hackney",
        "Alexander Schwartzman",
        "Judah Engel",
        "Christina Ba",
        "Minglai Yang",
        "Christopher Wang",
        "Chen Yang",
        "Guangze Luo",
        "Soham Dinesh Tiwari",
        "Vaibhav Shah",
        "Pablo Paniagua",
        "Tejas Polakam",
        "Mark Kejian Shi",
        "Sunjie Hou",
        "Mohamed Elfeki",
        "Andrew Park",
        "Yuan Xue",
        "Daniel Yue Zhang"
      ],
      "abstract": "An agent can get every tool call right and still fail the job. Large language model (LLM) agents are starting to take on office work for enterprises, such as reading mail, updating records, and drafting documents, yet existing benchmarks mostly grade whether an agent can handle its tools. This work is done with other people, and that is the hard part: asking the colleague who knows, waiting for the one who decides, and telling those who are affected. We introduce Cooperation Bench, a benchmark that grades these three things in tasks where an employee is away and leaves one request behind. The agent takes over the employee's accounts and has to finish the job with live colleagues who take a few minutes to reply and hold information the agent can learn only by asking. The workplace does not stand still, as the clock runs at real speed and new messages arrive while the agent works. Cooperation Bench has 75 tasks, 25 public and 50 private, set in one simulated property-management company with 11 office services and 287 tools. The work is long, with a median of 217 tool calls and up to 2,449 in runs that pass, and 5,557 in the longest run of all. We evaluate twenty-two models from twelve providers over three runs per task, and the best model solves only 38.7% of the tasks reliably. Models fail in three ways: they do not ask, they do not wait, and they do not tell. In 69 of the 75 tasks, not asking is the most common of the three. The two leading models score almost the same and fail differently, with Claude Fable 5.2 mostly not asking and GPT-6.2 Astra mostly not telling. We release the 25 public tasks on Hugging Face at https://huggingface.co/datasets/ScaleAI/cooperation-bench.",
      "published": "2026-12-09T16:37:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.15271v1",
      "pdf_url": "https://arxiv.org/pdf/2612.15271v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.MA"
      ]
    }
  ]
};
