const PAPERS_DATA = {
  "last_updated": "2026-11-30 07:45:26 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Local Matters: Calibration Requirements in Online Conformal Forecasting",
      "authors": [
        "Manush Sanchela",
        "Pritam Anand"
      ],
      "abstract": "This paper emphasizes the significance of the Local Calibration Requirement (LCR) for probabilistic forecasting models used in real-time, risk-aware decision support. We first formalize different granularities of calibration requirements for probabilistic forecasting models and analyze existing models through the lens of these requirements. We show that, while Adaptive Conformal Inference (ACI) meets the global calibration requirement, it satisfies the LCR only to a limited extent, particularly under sudden distribution shifts. However, operational decisions are made over short time local operational windows, during which Prediction Intervals (PIs) may fail repeatedly even when the long-run coverage is on target. It necessitates the adoption of local evaluation metrics that quantify how often, and how severely, PIs fail within operating windows. Motivated by this analysis, we propose Locally Adaptive Conformal Inference (LACI), a simple modification of the ACI recursion that incorporates local coverage errors into its weighting mechanism to improve local calibration. We derive theoretical results showing that, under abrupt changes in the data distribution, LACI applies a stronger corrective update than ACI and hence can improve the calibration within operational local window. Extensive experiments on nine real-world energy datasets show that LACI improves the local calibration of ACI and its variants, along with a case study that shows that this improvement translates into lower operational costs in energy application.",
      "published": "2026-11-27T18:59:45Z",
      "abstract_url": "http://arxiv.org/abs/2611.37953v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37953v1",
      "categories": [
        "stat.ML",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation",
      "authors": [
        "Yaobo Liang",
        "Lin Luo",
        "Chengtang Yao",
        "Zhenhua Liu",
        "Xi Chen",
        "Sicheng Xu",
        "Xingyuming Liu",
        "Qingwen Yang",
        "Huizhi Liang",
        "Lingyu Kong",
        "Zili Lin",
        "Huanshuo Dong",
        "Zhiyan Zhang",
        "Qixiu Li",
        "ZhiYuan Feng",
        "Yuchen Lin",
        "Yizhong Zhang",
        "Hao Chen",
        "Lijun Sun",
        "Chenren Xu",
        "Ziqing GU",
        "Xin Jin",
        "Baining Guo",
        "Jiaolong Yang"
      ],
      "abstract": "Since the emergence of vision-language-action (VLA) models, research in generalist robot manipulation has increasingly focused on more complex models, incorporating diverse priors and broader modeling frameworks. While they have delivered increasingly strong results, we investigate how far a simple, general-purpose VLA architecture can go through effective supervision and pretraining. We present CogACT2, a deliberately simple VLA model for generalist robot manipulation. Our model combines a vision-language model with an action transformer and contains only 2.4B total parameters. We curate heterogeneous robot demonstrations and unify their actions in camera space through robust calibration. To extend supervision, we introduce ImageAct, which uses scene geometry to convert still images into robot motion targets. Despite its simplicity and compact size, our model outperforms a broad range of state-of-the-art models on diverse simulation benchmarks and achieves strong performance across three real robots on bimanual manipulation and dexterous hand tasks. Comprehensive analysis demonstrates the effectiveness of ImageAct and identifies key training and inference choices that contribute to strong VLA performance. These results demonstrate that simple VLA architectures can achieve strong generalist manipulation capabilities through scalable supervision and effective pretraining.",
      "published": "2026-11-27T18:59:03Z",
      "abstract_url": "http://arxiv.org/abs/2611.37948v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37948v1",
      "categories": [
        "cs.RO",
        "cs.AI",
        "cs.CV",
        "cs.LG"
      ]
    },
    {
      "title": "Bench the Weights: Can AI Agents Debug Neural Networks?",
      "authors": [
        "Robin Faro",
        "Antonio Lopardo",
        "Andrea Miele",
        "Aurelien Lucchi",
        "Ilija Bogunovic"
      ],
      "abstract": "Weight-space programming, the ability to read a network's weights and edit them directly without gradients, is an emerging capability of coding agents. We introduce Bench the Weights, a benchmark that tests whether AI agents can debug neural networks in weight space. Each of its 42 problems is a public pretrained network, from seven domains and with up to 230 million parameters, in which a bug-injection agent has placed two or three targeted bugs. The bugs touch at most 3% of the weights, are hard to spot, resist simple workarounds and can be reversed exactly. A solver agent receives the modified network with 25 minutes and 50 forward passes on a CPU, no gradients and no indication that anything has been changed, and we score the share of the lost performance it recovers on a hidden test split. Across 19 frontier models running in their providers' harnesses, the best agent, GPT-6.2 Astra in Codex, recovers 80% on average and solves 30 to 31 of the 42 problems, with at least 75% recovery, while most models recover between 10% and 38%. Trajectory analysis shows that agents usually locate the bugs but often undo correct edits that do not yet improve the score. Performance increases with more time, from 25% to 83% for Gemini 4 Neon at two hours, and has improved quickly across model releases.",
      "published": "2026-11-27T18:57:10Z",
      "abstract_url": "http://arxiv.org/abs/2611.37936v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37936v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "A Quantum Duality for Grokking Transformers",
      "authors": [
        "Yu-An Chen",
        "Henry Liao",
        "Jerry Yao-Chieh Hu"
      ],
      "abstract": "We present a quantum duality for Transformers, and use it to study Grokking. This duality originates from the exact correspondence between the kernel formulation of Transformers and coherent-state representation of bosonic quantum dynamical systems. We highlight its usefulness through a quantum-chaos-style analysis of Grokking in Transformer training dynamics. In particular, we introduce $\\underline{E}$qual-$\\underline{T}$ime-$\\underline{O}$rdered $\\underline{C}$orrelator (ETOC) to characterize the memorization-generalization transitions in Grokking. Our key insight is - ETOC predicts and locates Grokking during training, with key-key changes $\\textit{right before}$ Grokking and query-key changes $\\textit{right after}$ Grokking. This provides precise characterizations and effective detections of Grokking in real time. Numerical results on modular addition and multiplication tasks corroborate with our theory.",
      "published": "2026-11-27T18:56:43Z",
      "abstract_url": "http://arxiv.org/abs/2611.37934v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37934v1",
      "categories": [
        "cs.LG",
        "cond-mat.dis-nn",
        "cs.AI",
        "hep-th",
        "quant-ph"
      ]
    },
    {
      "title": "Training with Honeypots: Reshaping How LLMs Fail Under Adversarial Attacks",
      "authors": [
        "Samuel Simko",
        "Punya Syon Pandey",
        "Zhijing Jin",
        "Bernhard Schölkopf"
      ],
      "abstract": "Automated red-teaming of Large Language Models (LLMs) commonly relies on attack success rates (ASR) as a proxy for real-world harm, implicitly assuming that judge-detected violations correspond to actionable risk. In practice, safety judges are imperfect, and outputs that satisfy automated criteria for harm can vary widely in their operational usefulness. In this work, we investigate whether model failure modes can be reshaped so that, when defenses fail, they preferentially produce reduced-actionability outputs rather than highly actionable harm. Inspired by honeypots in computer security, we construct responses that are frequently flagged as harmful by automated judges yet provide limited real-world operational value, and treat them as hard negatives in the safety training pipeline. Our findings show that shaping how models fail under attack can improve overall safety by reducing both the real-world impact and the frequency of harmful failures, and serves as a practical complement to ASR-based evaluations. Our code is available at https://github.com/samuelsimko/training_with_honeypots.",
      "published": "2026-11-27T18:52:43Z",
      "abstract_url": "http://arxiv.org/abs/2611.37917v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37917v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "A Proactive Longitudinal Clinical Agent for ICU Monitoring",
      "authors": [
        "Qian Yang",
        "Pengcheng Qiu",
        "Qiaoyu Zheng",
        "Kai Wang",
        "Shanhua Tang",
        "Yue Qiu",
        "Weidi Xie",
        "Ya Zhang",
        "Chaoyi Wu"
      ],
      "abstract": "Intensive care unit (ICU) monitoring requires continuous integration of evolving patient records, yet conventional alarm systems lack comprehensive contextual explanations and patient-specific adaptability, generating redundant alerts and still burdening clinicians with repeated review. We developed ICUGuardian, a longitudinal clinical agentic assistant powered by large-language models. It is a multi-agent system with chronological clinical memory that coordinates ICU-specific tools and draws on clinical guidelines to support proactive monitoring and free-text interaction with clinicians. In time-gated replay evaluation with 317.5 patient-days (7,742 hourly decision points) from MIMIC-IV, eICU-CRD and NWICU, ICUGuardian achieved the highest F1 for intervention anticipation and deterioration detection among rule-based, machine-learning and five single-agent LLM baselines. Compared with the GPT-5.5 single-agent baseline with basic memory support, Qwen3.5-based ICUGuardian increased intervention recall from 54.1% to 78.7% with 43.9% fewer alerts and reduced question-answering hard failures from 16.9% to 7.6%, alongside consistent improvements over the same-backbone Qwen3.5 baseline. In source-blinded manual review, ICU physicians judged 82.6% of alert times appropriate, typically hours before treatment, and in interactive use rated 93.7% of answers usable and 97.6% free of safety concerns. These results support language-model agents with persistent memory as clinician-supervised assistants for ICU monitoring.",
      "published": "2026-11-27T18:48:28Z",
      "abstract_url": "http://arxiv.org/abs/2611.37906v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37906v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Neurosymbolic disaster assessment from satellite imagery",
      "authors": [
        "Arushi Gupta",
        "Tianyuan Huang",
        "Zhecheng Wang",
        "Joy Hsu",
        "Jiajun Wu"
      ],
      "abstract": "After disasters, responders use satellite imagery to quickly assess damage and guide response at scale. As priorities evolve, they need timely answers about affected areas, such as how many homes were destroyed or the density of blocked roads. Yet answering these questions accurately and efficiently remains challenging. Here, we introduce SIREN, a neurosymbolic framework that predicts properties of entities such as buildings and roads from satellite imagery and combines these predictions through explicit reasoning to answer diverse questions. Across 15 disasters spanning six types, SIREN estimates counts more accurately than state-of-the-art remote-sensing foundation models and frontier vision-language models, reducing error by 7.7-28.9% on questions that combine multiple conditions. By reusing intermediate results across questions, SIREN reduces model computation by 4.4-27.7-fold compared with baselines. SIREN also learns effectively from limited annotations and transfers to three disasters without event-specific calibration. Ultimately, SIREN provides an accurate, efficient and flexible approach to disaster assessment.",
      "published": "2026-11-27T18:47:03Z",
      "abstract_url": "http://arxiv.org/abs/2611.37905v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37905v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Monitoring Activations for Real-Time Detection of Cyber Misuse",
      "authors": [
        "Carlo Alfano",
        "Adam Stein",
        "Neil Gollapudi",
        "David Renardy",
        "Nick Fram"
      ],
      "abstract": "A large language model (LLM) that helps a defender secure a system can also assist a user attempting to compromise it. To prevent harmful misuse of LLMs, monitors can be used to recognize when a user starts misusing it and when the LLM starts to provide harmful assistance. However, using a second LLM to check each step of an agentic interaction adds significant inference cost and latency often making this impractical. We introduce Iris Cyber Probe (ICP), a small recurrent classifier that reads the deployed model's activations at every token. We train ICP on top of Beam-501B-A23B using over a million labeled chunks of agentic traces sourced from automated red teaming and vendors where labels identify harmful user requests and model assistance. ICP detects 93.1% of harmful test chunks compared with 72.7% from a Kimi K3 text monitor, when calibrated to flag at most 5% of benign validation traces. For practical real-time use, we integrate ICP into vLLM and SGLang. With SGLang, we measure only a 0.6% reduction in output throughput at 64 concurrent users when the probe runs on one additional GPU.",
      "published": "2026-11-27T18:12:13Z",
      "abstract_url": "http://arxiv.org/abs/2611.37857v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37857v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Generalization, Explainability and Limitation of Weight-Space Programming",
      "authors": [
        "Ali Sharifi-Zarchi",
        "Amir Bahmani"
      ],
      "abstract": "The surprising ability of large language models (LLMs) to work directly on the weights of neural networks, known as weight-space programming, may be a genuine capability, or a limited one that is largely explained by their familiarity with widely used architectures. The evidence so far comes from few experiments on such architectures, and how far the ability generalizes to new networks and tasks remains unclear. We introduce the Weight Engineering Benchmark (WEBench), with 210 tasks in 56 families that cover 10 categories of operations for creating, modifying and analyzing networks. We deliberately focused on small networks so that failures cannot be attributed to scale. Each task family is hardened by varying one design factor at a time, to find where its pass rate declines. Every task has at least 3 instances, in many cases on different networks. We evaluated GPT-6-Astra (Astra) once on each instance in an agentic setup, with up to 90 replies and at most 50 runs of a network. Astra passed 1,218 of 1,461 scored instances (83%). It generalized to networks with rare sine or triangle-wave units and to sequences of a million steps, and it passed all 448 instances in which the weights alone determine the answer. Many of its successes can be explained by techniques that a human can follow and check, such as the Chinese remainder theorem, covariances solved from stored statistics, and exact proofs. Its generalization nevertheless has a clear limit. Astra failed in all 10 categories, and 8 of them contain tasks on which it failed the majority of the instances. Almost all of its failures arise where the weights were learned and the answer depends on real data that it cannot see. In the failures that we analyzed, it had acted on a wrong assumption without a check that could expose it. Task statements, weights and records of all attempts are at https://github.com/StanfordBioinformatics/WEBench.",
      "published": "2026-11-27T18:03:35Z",
      "abstract_url": "http://arxiv.org/abs/2611.37841v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37841v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Explanation-Guided Distillation for Human-Aligned LLM-Judges",
      "authors": [
        "Pouya M. Ghari",
        "Heinrich Peters",
        "Jialu Wang",
        "Navid Hashemi",
        "Alireza Hashemi",
        "Asad A. Butt",
        "Joseph Hoover",
        "Morteza Dehghani",
        "James R. Rae"
      ],
      "abstract": "Large language models (LLMs) are increasingly used as automated evaluators designed to emulate human judgment, yet reliably matching human ratings remains a challenge. Prompted LLM judges often lack task-specific supervision, while specialized reward models are prone to overfitting. We propose Exp-Eval, a framework that combines the strengths of both approaches by distilling structured, criterion-level explanations from a strong LLM judge into lightweight models trained on task-specific supervised data. The system decomposes evaluation into two components: a rating module that predicts human scores and an explainer module that generates structured evidence to support those predictions. To promote the usefulness of the explanations and encourage exploration of the explanation space, Exp-Eval introduces an RLHF-based training procedure for the explainer module. The explainer is first fine-tuned on teacher-generated explanations and then refined via RLHF, using a reward signal provided by the rating module, which is constructed based on observed ratings in the supervised data. To improve robustness under distribution shift, we introduce an online active ensembling strategy that dynamically combines the rating module's scores with the teacher's ratings under a label query-budget, with provable sublinear regret guarantees. Experiments across diverse domains show that Exp-Eval improves correlation with human judgments over strong LLM-as-a-judge baselines while maintaining efficiency. These results demonstrate that Exp-Eval offers a flexible, efficient, and human-aligned solution for scalable system evaluation.",
      "published": "2026-11-27T17:52:26Z",
      "abstract_url": "http://arxiv.org/abs/2611.37828v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37828v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Generating Graphs for a Reason: Explanation-Conditioned Adapters for Discrete Flow Matching",
      "authors": [
        "Jonas Teufel",
        "Clemens Binz",
        "Pascal Friederich"
      ],
      "abstract": "Generative models based on discrete flow matching can now efficiently produce molecular graphs for a specified target property. The properties of a graph often result from particular structural motifs within it. However, since different motifs can lead to the same property value, conditioning on the value alone offers no control over which of them a generated graph contains. For predictive models, such motifs can be identified using methods from explainable artificial intelligence (XAI), a field that aims to explain why a model makes a given prediction. In this work, we use the explanations of a self-explaining graph neural network to inform the generation, so that a graph can be requested not only for a target property value but also for the structural concept through which it reaches that value. For this purpose, we propose an adapter-based approach, in which a pretrained discrete flow matching model is kept frozen and receives the property and the concept through separate trainable adapters. New conditions can thereby be added to the same pretrained generator at the cost of training one adapter each. To satisfy both conditions at once, we additionally apply Feynman-Kac steering, which discards unpromising candidates during generation. On a synthetic dataset with known structure-property relationships, the adapters and steering together raise the share of generated graphs that satisfy both conditions from 4% for the unconditional base model to 54%. We believe that our approach extends the role of explanations from interpreting predictive models to controlling generative ones, making it possible to generate graphs that exhibit a target property for a known structural reason.",
      "published": "2026-11-27T17:34:22Z",
      "abstract_url": "http://arxiv.org/abs/2611.37801v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37801v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Human-Steered Recursive Improvement in a Month-Long Virtual Cell Research Campaign",
      "authors": [
        "Zhiyu Wang",
        "Jinling Yuan",
        "Bingxin Zhou",
        "Jin Li"
      ],
      "abstract": "Autoresearch systems, which run experiments and improve their own results, have advanced mostly where every attempt can be scored quickly and cheaply, in runs of days and with no people after launch. Real research differs on all three counts, since it runs for months, its true evaluation is expensive and rare, and people take part throughout. We therefore ask whether autoresearch can keep improving over a month and what sustains it, whether it can work when true evaluation is scarce, and what human involvement it needs. To study these questions, we propose human-steered recursive improvement and implement it in Praxist-RA, a research assistant that couples a general human-interaction harness with the Praxist autoresearch harness. A human team steers and edits both harnesses, while the agent harness manages an evolving local proxy that stands in for the scarce official evaluation. We ran this system for a month on the Virtual Cell Challenge 2026, which has a hidden validation grader that allows two submissions a day and a held-out test grader that scores each team's final entry once, when the challenge closes. The resulting model, VenusCell, raised the official validation score from 0.1041 to 0.2342, and its final entry ranked in the top 8.4% (123/1,458) on the validation leaderboard and the top 12.6% (102/807) on the test leaderboard, for an estimated $7,703. Along the way, we showed that a local proxy for the rationed official grader can be learned, its correlation with the official score rising from 0.24 to about 0.8, and found that improving this proxy and the harness sustained the rise in score. We further analysed human involvement systematically and found that interpreting the official results helped more than proposing methods, and that a few short messages a day were enough to steer the campaign.",
      "published": "2026-11-27T17:00:53Z",
      "abstract_url": "http://arxiv.org/abs/2611.37759v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37759v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "q-bio.QM"
      ]
    },
    {
      "title": "Learning Patient Representations from Partial Observations through Reconstruction and Latent Prediction",
      "authors": [
        "Max Krähenmann",
        "Andrea Agostini",
        "Simon Böhi",
        "Moritz Vandenhirtz",
        "Julia E. Vogt",
        "Thomas M. Sutter",
        "Ece Ozkan"
      ],
      "abstract": "Intensive-care records only provide partial observations of a patient: measurements are sparse, irregular and noisy, and their choice and timing follow clinical practices that vary across clinicians and hospitals. Moreover, clinical risk and diagnosis predictions are most useful early on in a stay, and labels for these tasks are scarce and costly to acquire, as many require expert review. Self-supervised pretraining can learn the structure of large unlabelled cohorts and yield reusable representations, but its dominant objectives, masked reconstruction and forecasting, operate in input space: they supervise the representation only through errors on individual measured values, which incentivizes retaining low-level detail instead of semantics. We introduce GLIMPSE (Global Latent Inference and Masked Prediction for Sparse EHR), a sparse masked autoencoder that encodes only observed measurements and adds a latent prediction objective whose target lies largely outside its context: it predicts the representation of a whole stay from a glimpse of it. On two adult and one paediatric cohort, GLIMPSE learns better representations than state-of-the-art self-supervised encoders for mortality, length-of-stay and diagnosis prediction, and its advantage over these encoders grows when labels are scarce and holds when observations are limited.",
      "published": "2026-11-27T16:55:35Z",
      "abstract_url": "http://arxiv.org/abs/2611.37749v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37749v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "HistXLS: Cross-Lingual Text Summarization of Historical Documents",
      "authors": [
        "Matthias Schöffel",
        "Marco Zeulner",
        "Matthias Aßenmacher",
        "Esteban Garcés Arias"
      ],
      "abstract": "An edition of approximately 2,600 medieval Latin charters issued by Emperor Frederick~II (1194--1250) requires \\emph{Kopfregesten}---standardized single-sentence German summaries following strict diplomatic rules. Writing them manually demands senior Latin scholars and remains a major bottleneck in the multi-decade project. We investigate the potential of large language models (LLMs) for this low-resource cross-lingual summarization task, comparing few-shot prompting, modular translation/summarization pipelines, and parameter-efficient end-to-end finetuning across encoder--decoder and decoder-only architectures ranging from 0.3B to 72B parameters. To assess quality beyond standard NLP metrics, we develop an evaluation framework that aggregates 14 metrics across five equally weighted categories into a composite score in $[0,1]$, using an LLM-as-a-Judge to verify the diplomatic rules that surface-level metrics miss. A finetuned Qwen2.5-72B achieves the best overall score, and a finetuned 8B model surpasses the strongest 70B few-shot result; nevertheless, guideline-explicit few-shot prompting remains a competitive training-free baseline for large models, but it fails for small ones. Modular pipelines perform substantially worse: first-stage errors propagate irreversibly, as the second stage never attends to the original source. The finetuned small models (3B--8B) run on consumer hardware, making them deployable in a resource-constrained workflow as draft-generation tools with expert review.",
      "published": "2026-11-27T16:54:34Z",
      "abstract_url": "http://arxiv.org/abs/2611.37746v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37746v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "What an RL agent relearns, retains and overlooks when its world is patched",
      "authors": [
        "Ding Wang",
        "Xingyu Guo",
        "Junru Jin",
        "Jianbo Qiao",
        "Shu Wu",
        "Qiang Liu"
      ],
      "abstract": "Reinforcement learning (RL) agents are trained in one version of a world and deployed in the next, yet how a policy absorbs a real change is rarely measured, because real changes cannot be undone. In a game under active development they can be: every update (patch) is a documented list of rule edits, each of which can be reverted. Here we present SpireZero, a small agent that learns Slay the Spire 2 from its own play on the released game code, and follow it through real updates. SpireZero wins 73% of games at the highest difficulty, matching an independent, more heavily engineered agent. Small learning steps keep it improving over billions of decisions without loss of plasticity. One update, traced to a single card, was repaired within hours without loss of earlier skill; another, spread over 40 cards, only slowly. Both agents share one limit: abandoned options are rarely found again, and strategies that need several cards together are rarely found at all.",
      "published": "2026-11-27T16:49:39Z",
      "abstract_url": "http://arxiv.org/abs/2611.37737v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37737v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "REE-BoN: Efficient Best-of-N Scoring via Depth-wise Retrieve-Rerank",
      "authors": [
        "Tianyi Li",
        "Aditya A. Ramesh",
        "Nacime Bouziani",
        "Jens Lehmann",
        "Stefanos Laskaridis"
      ],
      "abstract": "Best-of-N selection scores N candidates with a reward model, requiring N full forward passes. Since intermediate transformer layers are known to carry rich task-relevant information, we ask whether early layers of a reward model can filter candidates before committing to full-depth evaluation. We propose REE-BoN, a \"retrieve-rerank\" pipeline along the depth axis of a reward model: shallow layers cheaply narrow the candidate set, and deeper layers discriminate among the shortlist. To make early layers reliable filters, we train lightweight exit heads on a frozen backbone with a margin-weighted multi-response Bradley-Terry loss. We jointly optimize which layers filter and how many candidates each keeps on a small calibration set, but also provide a zero-calibration alternative. With a default setting shared by all 20 configurations, spanning five reward models, two preference datasets and two policies, the pipeline cuts reward-model scoring FLOPs by 41% on average. In 17 of the 20 configurations, its selection quality is at most 1% below full depth, on a scale normalized between random and oracle selection. When savings are reinvested into additional candidates, the pipeline improves selections at matched budget.",
      "published": "2026-11-27T16:27:07Z",
      "abstract_url": "http://arxiv.org/abs/2611.37705v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37705v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "PREP: Predictive Polymorphic Memory for Long-form Egocentric Videos",
      "authors": [
        "Lorenzo Venturoli",
        "Nikola Popovic",
        "Alessio Tonioni",
        "Yongqin Xian",
        "Luc Van Gool",
        "Federico Tombari",
        "Danda Pani Paudel"
      ],
      "abstract": "Long-form memory is crucial for egocentric video understanding and its applications in augmented reality and robotics, since questions often hinge on what happened, who was involved, when, and where, minutes or hours earlier. However, existing memory methods are too specialized. Episodic methods lose visual and spatial detail, while spatial methods ignore events and time. None holistically outperforms a general-purpose vision-language model (VLM), and most cannot process streaming video or require hundreds of megabytes per hour. We propose PREP, a streaming memory framework with two branches. The polymorphic branch organizes memory as an evolving tree of concepts, from one-time events to abstract routines. The predictive branch poses challenges about incoming frames, answers them from memory, and forwards the results to the polymorphic branch, which incorporates missing information or reinforces existing knowledge. Built entirely from training-free VLM agents, PREP achieves state-of-the-art results on five episodic and spatial egocentric benchmarks, runs on streaming video in real time, and uses under 1MB/hour of storage. Our analysis shows that PREP retrieves correct evidence more often than competing methods, while nodes summarizing recurring patterns improve accuracy and efficiency. Project page: http://prep.insait.ai.",
      "published": "2026-11-27T16:16:13Z",
      "abstract_url": "http://arxiv.org/abs/2611.37686v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37686v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Structured Token Statistics Transformer: Linear-Time Attention via Tighter Coding-Rate Bounds",
      "authors": [
        "Menghui Zhou",
        "Po Yang"
      ],
      "abstract": "Token Statistics Transformer (ToST) obtains linear-time attention by summarizing projected tokens through coordinatewise second moments. This efficient statistic omits cross-coordinate moments: for fixed projections and memberships, different joint second-order structures can produce the same diagonal filter. Its coding-rate upper bound is tight only when the projected group moments are diagonal, a condition that a shared learned basis need not satisfy for each input. We introduce Structured Token Statistics Transformer (SToST), which retains joint moments within small feature-coordinate groups. Applying the Hadamard--Fischer inequality yields a coding-rate upper bound that is no looser than ToST's diagonal surrogate under matched projections and memberships, and strictly tighter when a retained within-group off-diagonal moment is nonzero. A gradient step produces Structured Token Statistics Attention (STSA), replacing scalar coordinate gates with small positive definite linear solves. Singleton groups recover the theoretical ToST operator. Group sizes may differ; when their maximum size is bounded independently of sequence length and head width, the statistical core retains ToST's $O(np)$ time and $O(p)$ statistics storage, with additional constant overhead. In single-run size-two-group pilots, SToST improves CIFAR-10 accuracy from 86.42% to 86.81% and reduces WikiText-2 test perplexity from 326.09 to 318.91, with higher measured training time in both settings. The resulting architecture preserves selected cross-coordinate statistics without introducing token-pair attention.",
      "published": "2026-11-27T15:33:23Z",
      "abstract_url": "http://arxiv.org/abs/2611.37614v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37614v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "AutoAlphaBench: Can an Agent Find Alpha that Survives the Future?",
      "authors": [
        "Kangcheng Deng",
        "Qixuan Yang",
        "Hui Cai",
        "Jiacheng Lu",
        "Xianwei Li",
        "Rui Sun",
        "Beidi Luan",
        "Jing Li",
        "Zuo Bai"
      ],
      "abstract": "Large language model agents can increasingly carry out multi-step research workflows, raising two questions for autonomous research: which problems are worth investigating given a research objective, and how well can agents investigate them? Yet existing evaluations offer limited evidence on how much of an agent's performance reflects its choice of research problem and how much reflects its ability to execute an investigation. We introduce AutoAlphaBench, a benchmark for autonomous research in quantitative factor discovery. In Easy, agents investigate a supplied hypothesis. In Undirected, Directed, and Sequential, agents choose their own hypotheses with different information available at selection. Across 35 batches, nine model configurations, and 3,495 task records, trajectories reveal a striking gap in research allocation: Opus 5.5 repeatedly explores low-yield hypotheses, while Step 5 Preview and DeepSeek V4.1 Flash explore productive research directions more frequently. These findings motivate evaluating how agents allocate investigations across hypotheses alongside how well they execute each investigation.",
      "published": "2026-11-27T15:32:12Z",
      "abstract_url": "http://arxiv.org/abs/2611.37610v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37610v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Conformal Cache: Reliable Proxy-Discrepancy Caching for Fast Generative Inference",
      "authors": [
        "Wenxiao Wu",
        "Yukang Feng",
        "Yachen Gao",
        "Chengming Xu",
        "Moran Li",
        "Jingyu Li",
        "Ming Xie",
        "Xiaobin Hu",
        "Xinwei Sun",
        "Jing-Hao Xue",
        "Nong Sang",
        "Yanwei Fu"
      ],
      "abstract": "While diffusion and flow-based generative models have achieved impressive performance in high-fidelity image and video synthesis, this capability comes at the cost of substantial inference overhead during iterative sampling. Cache-based acceleration alleviates this cost by reusing intermediate computations across adjacent denoising or transport steps, typically relying on lightweight proxy discrepancies to decide when cached outputs should be refreshed. However, such proxy-discrepancy rules are inherently unreliable: the proxy is only a point estimate of the inaccessible oracle discrepancy and can misalign across prompts, timesteps, and generation dynamics. This mismatch induces asymmetric failures: proxy underestimation may cause unsafe reuse of stale cached computations and degrade generation quality, while proxy overestimation leads to overly conservative refreshes and reduced acceleration. To address these issues, this paper introduces Conformal Cache, dubbed CCache, a training-free conformal calibration framework for reliable cache-based generation acceleration. Our key insight is to formulate cache reuse as a one-sided risk-control problem and adaptively calibrate a timestep-wise upper correction for the signed proxy-to-oracle gap based on split conformal prediction. CCache is plug-and-play and can be integrated with different proxy-discrepancy caching baselines without structural modifications or parameter updates to the generative model. Extensive experiments on image and video generation demonstrate that CCache improves generation quality and cache reliability while preserving favorable speed-quality trade-offs. The source code is available in https://github.com/Wu-Wenxiao/CCache.",
      "published": "2026-11-27T14:59:59Z",
      "abstract_url": "http://arxiv.org/abs/2611.37574v1",
      "pdf_url": "https://arxiv.org/pdf/2611.37574v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    }
  ]
};
