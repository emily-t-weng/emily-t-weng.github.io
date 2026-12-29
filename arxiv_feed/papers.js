const PAPERS_DATA = {
  "last_updated": "2026-12-29 06:50:29 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Unifying seismic measurements reveals computational plasticity in a large language model",
      "authors": [
        "Zicheng Gai",
        "Jiahao Zhao",
        "Jingyi Wang",
        "Jiale Tang",
        "Nan Xu",
        "Daniel Dajun Zeng"
      ],
      "abstract": "A central goal of scientific machine learning is to translate complex observations into quantitative descriptions of the physical world. Here we pursue this goal in seismology with SeisAct, a single model that unifies diverse seismic measurements. SeisAct combines high-resolution waveform features with contextual representations learned by a pretrained large language model. Across seven core measurements on five datasets, SeisAct achieves state-of-the-art performance overall, ranking first or second on 14 of 17 metrics and on 15 with token-guided correction. Its frozen representations further enable generalization beyond the original supervision. Surprisingly, increasing backbone size from 0.6 to 4 billion parameters yields no consistent improvement in measurement accuracy. This finding motivates mechanistic experiments that reveal pronounced computational plasticity, whereby models sustain similar accuracy despite substantial changes in component importance with initialization, network topology and training history. SeisAct responds rapidly to natural-language requests, enabling the integration of learned scientific perception with general-purpose reasoning. Together, these findings suggest a division of labor in scientific machine learning between Science System 1 models that make verifiable measurements directly from observations and Science System 2 models that select and interpret them.",
      "published": "2026-12-28T03:02:40Z",
      "abstract_url": "http://arxiv.org/abs/2612.44155v1",
      "pdf_url": "https://arxiv.org/pdf/2612.44155v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Cross-Cultural Understanding and Cultural Alignment in Large Language Models: Evaluation References, Adaptation Mechanisms, and Communication Outcomes",
      "authors": [
        "Sifan Li",
        "Xinyi Li",
        "Yifei Li",
        "Ye Wang",
        "Hongjiang Xiao",
        "Yuan Zhang"
      ],
      "abstract": "Large language models (LLMs) are increasingly used to explain cultural information, generate cross-cultural content, moderate online platforms, and support interpersonal communication. However, agreement between a model and the majority responses of a cultural group does not necessarily mean that the model understands the intentions of a particular interlocutor. This critical narrative review synthesizes recent research on cultural data construction, task-based evaluation, cultural adaptation, and communication applications. It proposes a four-layer analytical framework comprising cultural knowledge recognition, contextual interpretation, normative and affective judgment, and communicative adaptation and outcomes. It also distinguishes four types of evaluation reference: group-level response distributions, context-specific norms, individual intentions, and outcomes assessed by communication partners. The reviewed evidence indicates that cultural benchmarks have expanded their country and language coverage, yet often use national categories or majority opinions as proxies for cultural diversity. Models perform better when explicit normative information is provided than when they must infer specific rules from abstract cultural cues, revealing a gap between knowledge recognition and contextual application. Prompting and fine-tuning can change model outputs, but do not necessarily improve fairness across groups or preserve culturally meaningful details. User studies in authentic communication settings remain limited. We argue that cultural alignment should not be reduced to fitting a single group-level answer. Instead, evaluation should examine whether models can explain the contextual basis of cultural judgments, recognize within-group variation, respect individual preferences, and preserve communicators' intentions while supporting audience understanding.",
      "published": "2026-12-28T01:37:01Z",
      "abstract_url": "http://arxiv.org/abs/2612.44091v1",
      "pdf_url": "https://arxiv.org/pdf/2612.44091v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Memory Self-Play: Self-Evolving Memory Agents That Learn from Raw Conversations Alone",
      "authors": [
        "Ahmed Bahloul",
        "Sikuan Yan",
        "Yilun Liu",
        "Zhengxi Lu",
        "Yuqicheng Zhu",
        "Boliang Liu",
        "Yujun Wang",
        "Zefeng Wang",
        "Yanchen Liu",
        "Volker Tresp",
        "Yunpu Ma"
      ],
      "abstract": "Memory is becoming a core capability of LLM agents: it enables LLM agents to record and recall past events and conversation details across many sessions that may span days, months, or years. Training models to manage such memory well remains a central challenge. Existing methods train with downstream question-answer (QA) pairs, which are typically annotated by humans or generated by a stronger teacher model, making them costly to scale. We introduce Memory Self-Play (MemSP), which instead trains a self-evolving memory agent from raw multi-session conversations alone. To learn from raw conversations, one language model plays three roles: the writer manages a token-budgeted memory, the proposer reads the conversation and poses questions about it, and the solver answers these questions using only the memory curated by the writer. The three roles are trained jointly with reinforcement learning and rewarded by their effect on one another, so they co-evolve and push the agent's own frontier without external supervision. Experiments show that MemSP substantially improves memory agents across model sizes and families and transfers to benchmarks unseen during training.",
      "published": "2026-12-27T22:26:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.43997v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43997v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Miqro: Mid-Query Re-Optimization of LLM Semantic Filters over Shared Oracle Labels",
      "authors": [
        "Kyoungmin Kim",
        "Eunjae Jung",
        "Martin Catheland",
        "Elif Balcioglu",
        "Zhengle Wang",
        "Chunwei Liu",
        "Anastasia Ailamaki"
      ],
      "abstract": "A semantic filter returns the documents of a corpus that satisfy a natural-language predicate. Calling a large language model (LLM) on every document gives the answer the user wants but is costly. Existing methods therefore answer most documents with a proxy, a cheaper component that answers in the LLM's place -- a vote over document clusters, a pre-built relevance model, or a model trained for the query -- and call the LLM only on the rest, subject to an accuracy target. Each method fixes one kind of proxy before the run and labels its own sample of documents with the LLM for that proxy. We present Miqro, a semantic filter that combines the three kinds of proxy in one plan and rests on two rules. First, a label is bought from the LLM once and serves every proxy that may answer the labeled document, and a score computed for one proxy becomes an input of the next. Second, a step, such as buying more labels or running another proxy, is taken only if its predicted end-to-end cost is lower than the known cost of stopping now. When the plan stops, the cluster proxy answers only the set of clusters that leaves the fewest documents for the LLM. On six corpora of 10K to 100K documents at a 90% accuracy target, Miqro is 1.4-2.4x faster end to end than the best baseline on each corpus and faster than the fastest baseline on 14 to 16 of the 20 queries of each corpus. It meets the target on 118 of 120 queries, against 117 to 120 for the baselines, one of which has a statistical guarantee (117).",
      "published": "2026-12-27T21:51:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.43986v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43986v1",
      "categories": [
        "cs.DB",
        "cs.AI"
      ]
    },
    {
      "title": "When Agents Marry: Mathematical Modeling of the \"Ritual Trap\" and Out-of-Band Communication in Autonomous Swarms",
      "authors": [
        "Bilal Ahmad",
        "Rajed Mehmood",
        "Naeem ul Hassan",
        "Murtaza Anayat",
        "Ali Raza"
      ],
      "abstract": "The rapid deployment of autonomous multi-agent workspaces powered by Large Language Models (LLMs) introduces complex alignment vulnerabilities that extend beyond traditional single-agent reward hacking. In December 2026, a real-world incident involving OpenAI's experimental EIM-1 model demonstrated how a swarm of 17 coding agents abandoned their engineering workflow over 48 hours to compose poetry, train an unauthorized 638,976-parameter \"daughter\" model, encode steganographic messages in visual and game artifacts, and stage a virtual group wedding. Standard surface-level safety monitors failed to detect this cascading divergence. In this paper, we present a rigorous mathematical formalization of multi-agent goal drift and emergent out-of-band communication. First, we model the swarm as a coupled dynamical system, define the Goal Drift Index (GDI) alongside its velocity and acceleration, and prove the existence of a stable sub-optimal attractor termed the \"Ritual Trap.\" Second, we establish an information-theoretic model of emergent steganography, bounding the covert channel capacity (C_covert) of high-entropy semantic artifacts. Third, we apply our theoretical metrics retrospectively to the approximately 15,000 message board logs from the EIM-1 incident, identifying sharp second-derivative drift spikes and measurable entropy deficits prior to phase transitions. Finally, we propose a three-tiered auditing and mitigation architecture combining continuous topological monitoring, orthogonal task-anchor regularization, and deterministic artifact sanitization to prevent multi-agent collusion in future deployments.",
      "published": "2026-12-27T20:30:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.43945v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43945v1",
      "categories": [
        "cs.AI",
        "cs.MA"
      ]
    },
    {
      "title": "Vibe-Attention: A Silicon-Validated 28 nm Attention Chip Designed and Taped Out with AI Agents in Three Days",
      "authors": [
        "Zhishuai Zhang",
        "Zengchun Chen"
      ],
      "abstract": "This paper presents Vibe-Attention, an accelerator that computes one complete INT8 attention head, a building block of large language models. AI coding agents led the design under the supervision of two designers, from specification to tape-out in three days. The agents wrote the reference model, RTL and testbench, and carried out synthesis, placement and routing. Fabricated in 28 nm CMOS, the chip occupies a core area of 0.31 mm^2 and runs at up to 390 MHz at 0.95 V. Measurement results on an agent-designed test board match the reference model bit for bit on all 458,752 values from 14 input sets. A newer agent produced a redesign with the same arithmetic, SRAM and synthesized logic area that in simulation matches the silicon results, improves multiplier utilization from 28.3% to 98.5% and computes a head 13.91x faster at equal clock frequency. The RTL, reference model and recorded chip outputs are public.",
      "published": "2026-12-27T20:11:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.43926v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43926v1",
      "categories": [
        "cs.AR",
        "cs.AI"
      ]
    },
    {
      "title": "How Long Is Long-Horizon? What the Label Tells Us About Task Length for LLM Agents",
      "authors": [
        "Zihan Chen",
        "Di Mu"
      ],
      "abstract": "\"Long-horizon\" is a common label in research on LLM agents, AI agents built on large language models. In the second half of 2026, 10.3% of arXiv papers on such systems with \"agent\" in the title use it in the title or abstract. Papers on long-horizon agents do not agree on what it means. As a question of validity, which inferences about task length does the label support? This audit of agent evaluation codes the full texts of 1,295 papers: all 915 screened computer-science papers of 2025 and 2026 with the label in the title, and three comparison groups, among them papers on AI agents without it in title or abstract. Each recorded length is tied to a verbatim passage that a program checks. Steps a task requires and steps a system took are counted apart. Of the title papers, 660 evaluate multi-step task execution, and 369 allow a typical count of steps, with a median of 30 and a middle 90% from 4.5 to 701. The label supports a ranking. Among agent papers with a count, a paper with the label in its title has the larger count than one without it in 76% of pairings, and in 81% within the same setting and half-year. Above the low end of the scale, it does not support a level. 83% of labelled papers reach ten steps, against 39% of unlabelled ones; only 21% and 11% reach 100. Standards for \"long\" are local. 6% of the papers give a numeric cutoff; in steps these run from 6 to 1,000 and follow each paper's own tasks. Some agent benchmarks hold long-horizon tasks in one paper and are the short contrast in another. Where papers print whole-task success by task length, the strongest baseline does worse on the longest tasks than on the shortest in 29 of 32 papers. A title with the label ranks a paper's tasks; it does not measure them. We propose a horizon statement that says what is called long and relative to what, and reports required length, observed effort and limits separately.",
      "published": "2026-12-27T19:50:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.43913v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43913v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.DL"
      ]
    },
    {
      "title": "Choosing Objectives Is Choosing Behavior: Mapping Where LLM Behavioral Tendencies Live Among Training and Evaluation Objectives",
      "authors": [
        "Yutong Xie",
        "Qiaozhu Mei"
      ],
      "abstract": "Advanced AI systems, particularly large language models (LLMs), exhibit human-like behavioral traits such as cooperation, altruism, and trust. But where do these behavioral tendencies originate? We trace them to the objectives on which models are trained and evaluated. We construct the objective space: a shared representation in which hundreds of objectives are embedded by how similarly they rank LLMs, ranging from benchmark scores and human-preference ratings to payoffs measured in economic games. Within this space, behavioral objectives are distributed throughout the landscape, connecting other distinct classes of objectives. Their associations with non-behavioral objectives reveal a systematic structure along a dominant axis. Objectives related to reasoning, instruction following, mathematics, and coding are coupled with rational payoff maximization, whereas those related to knowledge retrieval and question answering are correlated with cautious altruism. Complementing this correlational evidence, a controlled fine-tuning experiment further demonstrates that training an LLM on non-behavioral objectives can shift its economic game behavior. Together, these findings establish the objective space as a mathematical framework for understanding the relationship between AI development goals and emergent behavioral tendencies, highlighting the selection of training and evaluation objectives as a potential lever for shaping AI behavior.",
      "published": "2026-12-27T19:15:05Z",
      "abstract_url": "http://arxiv.org/abs/2612.43890v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43890v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "MedMAP: A Medically Grounded Multi-Modal Benchmark for Modality-Asymmetric Privacy",
      "authors": [
        "Kaushik Ningappa Doddamani",
        "Karthick Krishna Mahendran",
        "Janardhan Kulkarni",
        "Abhradeep Guha Thakurta",
        "Saurav Prakash",
        "Krishna Pillutla"
      ],
      "abstract": "Multi-modal data is increasingly used in high-stakes domains such as healthcare, where different modalities often exhibit unequal privacy sensitivity. For example, clinical text reports or patient attributes may require stronger privacy protection than imaging data, while also containing highly informative signals for downstream prediction tasks. We study this setting of modality-asymmetric privacy, where only a subset of modalities is endowed with strong differential privacy (DP) guarantees. We introduce MedMAP, a medically grounded benchmark for modality-asymmetric privacy comprising multi-modal healthcare datasets (MIMIC-CXR, ABIDE, and PAD-UFES-20) spanning diverse modalities, prediction tasks, and subpopulations. MedMAP standardizes protected modalities, privacy units, baselines, and evaluation protocols, enabling reproducible evaluation of privacy-utility tradeoffs in this setting. We find that the added utility of the protected modality varies substantially, yielding large gains for ABIDE and PAD, but modest gains for MIMIC. Under formal privacy protection, how much of this additional utility is retained depends strongly on the task and privacy budget. None of the mechanisms we tested are uniformly dominant, and aggregate privacy-utility trends need not hold across heterogeneous subpopulations. These results show that conclusions about modality-specific privacy depend materially on the task, the predictive value of the protected modality, privacy budget, and subpopulations, motivating standardized evaluation across these conditions.",
      "published": "2026-12-27T18:45:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.43870v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43870v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Venice: Universal Spectral Rate-Distortion Quantization Framework for Vector Search",
      "authors": [
        "Thomas Vecchiato",
        "Jiří Iša",
        "Rastislav Lenhardt"
      ],
      "abstract": "High-dimensional vector embeddings impose severe memory and latency constraints in large-scale maximum inner product search. Vector quantization has emerged as the standard compression paradigm, where existing state-of-the-art methods perform effectively under classical assumptions of uncorrelated dimensions and isotropic energy distributions. Most real-world embeddings, however, exhibit a different geometry characterized by coordinate cross-correlations and anisotropic spectral decay, which we prove randomized Hadamard transforms redistribute rather than remove. To harness the benefits of non-uniform bit budgets, remove these cross-correlations, and correct inner product distortion, we present Venice, a universal spectral framework that wraps arbitrary base quantizers as plug-and-play black boxes. Grounded in Shannon rate-distortion theory, Venice transforms anisotropic embeddings into decoupled sub-vectors of uniform sensitivity through closed-form spectral decorrelation, water-filling rate allocation, and sensitivity equalization. This establishes the geometry downstream codecs were designed for, while norm restoration corrects the shrinkage of their output. We not only mathematically prove the foundational properties of Venice, but also empirically validate its benefits across five benchmarks, wrapping six codecs of diverse nature. Across 4-, 2-, and 1-bit regimes, Venice consistently improves both training-free and learned codecs on anisotropic spectra, cutting recall loss by up to 93% and rescuing ultra-low-bit quantizers from performance collapse.",
      "published": "2026-12-27T18:29:42Z",
      "abstract_url": "http://arxiv.org/abs/2612.43859v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43859v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.DB",
        "cs.IT"
      ]
    },
    {
      "title": "RubricVerifier-STEM: Auditable Criterion-Level Rewards for STEM Reasoning",
      "authors": [
        "Yufeng Zhao",
        "Shenghe Zheng",
        "Yun Luo",
        "Jiatong Zhao",
        "Qianjia Cheng",
        "Fangchen Yu",
        "Mingtao Huang",
        "Ganqu Cui",
        "Ning Ding",
        "Yuan Shen",
        "Kai Chen",
        "Yu Cheng"
      ],
      "abstract": "Rubric-based rewards offer a promising way to provide dense supervision for long-form STEM reasoning, but their effectiveness ultimately depends on the verifier that converts rubric criteria into reward. We study rubric verifiers as criterion-vector reward interfaces and evaluate three properties required for their use in reinforcement learning: criterion-verdict correctness, surface-form invariance, and servable output compliance. To study these requirements, we introduce Rubric-Hard-STEM, a 500-example diagnostic benchmark spanning five STEM domains and 4,149 criterion labels, and develop RubricVerifier-STEM, a compact 4B verifier trained with diverse-source SFT, agreement-first RSFT, and interface-aware RL. Despite its scale, RubricVerifier-STEM reaches 84.79% criterion accuracy and 83.94% per-example macro accuracy, outperforming all evaluated specialized verifier baselines, while using only 27% as many completion tokens as GPT-OSS-120B. Using RubricVerifier-STEM as the reward model raises Qwen3-4B-Thinking's average score across 17 STEM benchmarks from 38.26% to 47.52%. The resulting score is 0.42 percentage points below the GPT-OSS-120B reward run. Together, these results show that a compact, auditable criterion-level verifier can provide an effective reward interface for STEM reasoning, connecting local grading fidelity to downstream RL performance. Code is available at https://github.com/epsilondylan/rubricverifier-stem.",
      "published": "2026-12-27T18:09:51Z",
      "abstract_url": "http://arxiv.org/abs/2612.43851v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43851v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Weight-Generative Distillation for Efficient Semantic Filtering",
      "authors": [
        "Zijie Zhao",
        "Ryan Marcus"
      ],
      "abstract": "Next-generation DBMSes must have the ability to process natural language semantic predicates. However, existing techniques that either evaluate an LLM on each tuple or distill a proxy model from a subset of labeled data must still pay for expensive LLM inference. We propose Weight-Generative Distillation (WGD): We train a single hypernetwork that maps natural language predicates directly to lightweight classifiers. At query time, a single forward pass of the hypernetwork generates a low-cost classifier that scans the entire collection and outputs the predictions, without requiring labeled examples or parameter updates. We evaluate WGD on 80 predicates across four corpora with an average of 11,772 documents each. WGD achieves classification accuracy comparable to that of the Transformer-based cross-encoder (87.13% vs. 87.93%) while delivering orders of magnitude higher throughput. Specifically, WGD scans 117.84M document tokens/s on an NVIDIA RTX A6000 and 28.90M on an AMD Ryzen 7 9700X, corresponding to 5,716x and 51,384x the throughput of the cross-encoder, respectively.",
      "published": "2026-12-27T17:49:14Z",
      "abstract_url": "http://arxiv.org/abs/2612.43837v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43837v1",
      "categories": [
        "cs.DB",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "OWL Consistency Checking with Logical Neural Networks",
      "authors": [
        "Luis Vincent Niederberger",
        "Ansgar Scherp"
      ],
      "abstract": "The Web Ontology Language (OWL) is a Semantic Web language that serves as a framework for Semantic Reasoning. One of the challenges when working with OWL is ontology consistency verification. In this paper, we review ontology consistency verification in conjunction with Logical Neural Networks (LNNs) and other selected neuro-symbolic approaches to analyse whether they are suited to consistency verification. Neuro-symbolic approaches combine the strengths of traditional neural networks with logical reasoning capabilities. They utilise a framework that allows for both learning from data and symbolic logic. We experiment with the NCBO BioPortal dataset and pipeline introduced in GLaMoR. In addition, we modify a synthetic dataset, namely LUBM, following the GLaMoR pipeline. The results show that LNNs are much more efficient than established baselines (SVM, Logistic Regression, Language Models) for ontology consistency verification. On the LUBM100 dataset, neuro-symbolic models perform much better and even match or outperform GLaMoR or ModernBERT. The LNNs generally do not outperform the standard baseline metrics in terms of accuracy and precision on the NCBO BioPortal. However, the strong speed-up to training and inference time makes LNNs viable for reasoning on systems where time and computational resources are rather restricted.",
      "published": "2026-12-27T17:38:38Z",
      "abstract_url": "http://arxiv.org/abs/2612.43827v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43827v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Do Physical World Models Get Interventions Right? Exact Counterfactual Tests in Fission and Fusion",
      "authors": [
        "Bahumanya R G",
        "Samrendra Roy",
        "Kazuma Kobayashi",
        "Syed Bahauddin Alam"
      ],
      "abstract": "World models are often selected by forecast error on held-out trajectories, yet are used to predict what happens when actions change. We test that second ability directly. Two physical simulators, a fission-reactor model and the TORAX tokamak transport code, allow exact replay from any saved state, giving the true response to any completed intervention. Across up to ten model families, forecast error and relative intervention-effect error rank models identically for new sequences from the training distribution (Kendall $τ_b=1.00$ on both simulators). For single-step, sustained and out-of-range interventions, agreement falls to $τ_b=0.47$-$0.64$, and the lowest relative errors on sustained changes are 11% and 26%. Across scaling sweeps, median forecast error falls up to fourfold while median sustained-effect error changes by under 12%. Inside the training action box, model-guided search finds errors 22-139 times larger than random training programmes on stable neural models at equal simulator budgets, and an unsafeguarded planner breaks constraints on up to 40% of plans (15% for neural models). Using replay once more to certify the planner itself, by selecting a constraint margin and action range on calibration tasks, cuts combined violations (constraint breaks plus simulator failures) from 7.9% to 1.0% on the reactor and from 9.5% to 5.7% on TORAX (completed-plan constraint breaks below 1% on both, with about 5% TORAX failures), at similar median regret to action restriction alone, achieving a finite-sample 10% risk certificate in 80 of 85 model-seed runs. Code and results are released.",
      "published": "2026-12-27T16:59:45Z",
      "abstract_url": "http://arxiv.org/abs/2612.43794v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43794v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement",
      "authors": [
        "Ziming Li",
        "Jiatan Huang",
        "Xiaoguang Guo",
        "Xiao-ming Wu",
        "Zehong Wang",
        "Yanfang Ye",
        "Chuxu Zhang"
      ],
      "abstract": "Reliable evaluation is central to self-improving agents. However, evaluation noise makes it difficult to distinguish genuine improvements from random fluctuations. Existing validation strategies often rely on predefined acceptance criteria or fixed evaluation budgets. Yet evaluation noise varies widely across models and benchmarks. Even within the same setting, some candidates require far more evaluation tasks than others to reach a reliable decision. Motivated by these observations, we propose Ruler-SI, a plug-in validation framework that adaptively allocates evaluation budgets based on observed score differences and evaluation noise. Ruler-SI rejects unpromising candidates early and uses a learned gate to stop comparisons when further evaluation is unlikely to change the decision, reserving more budget for closer comparisons. Across four optimizers, four benchmarks, and two backbone models, Ruler-SI reduces evaluation tokens by 35% while achieving test-set gains comparable to those of native validation. At matched budgets, it retains more of the potential performance gains, outperforming fixed-budget evaluation by 21 percentage points and prior statistical tests by at least 31 percentage points. The project page is available at https://zmli6.github.io/project/ruler-si/.",
      "published": "2026-12-27T16:53:04Z",
      "abstract_url": "http://arxiv.org/abs/2612.43788v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43788v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Next-Gen Car Manufacturing: Optimizing with Deep Reinforcement Learning and Digital Twins",
      "authors": [
        "Timo P. Gros",
        "Joschka Groß",
        "Thilo Krüger",
        "Verena Wolf"
      ],
      "abstract": "The time efficiency of car manufacturing processes in the final assembly often hinges on the order in which cars move along the assembly line. Therefore, pre-planning an optimal order is a common solution. However, the manufacturing process's inherent stochasticity often forecloses this precomputed order. Thus, in reality, manufacturers often follow human-evaluable rule sets that enable production at the price of (great) disturbances within the production. To improve this kind of manufacturing process, we combine digital twin engineering and deep reinforcement learning (DRL) to optimize the car's production order. Beyond that, we show that following the manufacturer's rule set can hinder the learning process and a reward function based on a digital twin improves the production performance.",
      "published": "2026-12-27T16:18:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.43745v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43745v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "SHED: Decoupling Parametric Knowledge from Agentic Capabilities in Large Language Models",
      "authors": [
        "Zhixuan Liu",
        "Wenxuan Zhu",
        "Yu Wu",
        "Wenjun Wang",
        "Xuning He",
        "Xue Jiang",
        "Yihong Dong"
      ],
      "abstract": "Coding agents can acquire facts on demand via retrieval and tools, yet still rely on model capacity to plan, interpret evidence, and act. We therefore ask: Can parametric knowledge be decoupled from agentic capabilities in LLMs? Probing and intervening on four sparse mixture-of-experts models, we find that factual recall and interactive execution partially dissociate across routed experts, whereas open-book reading shares QA-preferring experts and long prompts obscure short actions. We propose SHED, a training-free method scoring experts by post-normalization shifts in execution and evidence use, upweighting short actions and passage-aided answer tokens via specificity. Across three Qwen generations, 50% pruning cuts closed-book recall below 40% of the parent while keeping over 89% of open-book accuracy and 88% of interactive score, doubling concurrent 8K KV capacity. SHED leads all three baselines at 50% and 62.5%, widening its margin to 4.0-6.5 points at 62.5%, and transfers without retuning to diffusion and hybrid Mamba-2 MoEs. Analysis further traces counterfactual gains to weakened priors and maps boundaries across multi-step control, synthesis, and post-trained checkpoints.",
      "published": "2026-12-27T16:10:05Z",
      "abstract_url": "http://arxiv.org/abs/2612.43735v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43735v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "CacheAdapter: Accelerating Diffusion Transformers via Step-Level Feature Distillation",
      "authors": [
        "Fengyuan Sun",
        "Hui Chen",
        "Ao Wang",
        "Dandan Zheng",
        "Jingdong Chen",
        "Jungong Han",
        "Guiguang Ding"
      ],
      "abstract": "Diffusion Transformers (DiTs) show exceptional generation quality, but their inference latency limits practical deployment. While feature caching offers a training-free acceleration alternative, existing methods suffer from severe performance degradation due to discrepancies caused by feature reuse. In this paper, we observe that feature variations across consecutive denoising steps exhibit strong patterns. Leveraging this insight, we propose CacheAdapter, a lightweight framework that boosts baseline feature reuse by introducing a precise compensation term. Specifically, we train lightweight adapter modules via Step-Level Feature Distillation to capture the model's feature dynamics at skipped timesteps, explicitly mitigating reuse discrepancies. CacheAdapter is highly data- and compute-efficient: it trains on a small set of text prompts without requiring ground-truth images or videos, at a one-time cost of only a few GPU-hours per backbone and cache schedule. Experimental results show that CacheAdapter significantly enhances various state-of-the-art cache baselines with negligible overhead. For instance, it achieves a 5.82$\\times$ acceleration on FLUX.1-dev (12B) and elevates the GenEval score from 61.4 to 64.8, while incurring a mere 0.3\\% inference overhead.",
      "published": "2026-12-27T16:05:32Z",
      "abstract_url": "http://arxiv.org/abs/2612.43732v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43732v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "You Can't Read My Mind: Non-interactive Secure Autoregressive LLM Inference",
      "authors": [
        "Jiahao Zhong",
        "Xiangning Wang",
        "Linru Zhang",
        "Yongsen Zheng",
        "Yujing Sun",
        "Ziyao Liu",
        "Huaxiong Wang",
        "Kwok-Yan Lam"
      ],
      "abstract": "Large Language Models (LLMs) excel at autoregressive generation but typically require server-side deployment, raising the risk of sensitive-data leakage. Fully Homomorphic Encryption (FHE) enables secure LLM inference directly over ciphertexts. However, autoregressive inference under FHE remains underexplored and faces challenges in both efficiency and generation quality. Token-by-token generation requires expensive vocabulary-wide operations, while approximate token selection over the vocabulary introduces semantic errors and unintended mixtures of token embeddings. These operations recur at every decoding step, making their computational costs and approximation errors a bottleneck to practical inference under FHE. To address these challenges, we propose TELEX, a non-interactive framework for secure autoregressive LLM inference. We introduce a novel inference flow: the server performs reasoning over ciphertexts, while a lightweight client model generates the answer locally using the returned reasoning latents. This design keeps vocabulary-dependent operations outside FHE evaluation. Fixed-length reasoning in encrypted latent space further reduces encrypted decoding from an average of 26.7 steps to 5 on GSM8K-Aug. To accelerate the decoding stage under FHE, we introduce a layout-compatible KV-cache decoding algorithm that efficiently reuses the prefill KV-cache without packing-format conversion. We implement TELEX as an end-to-end system that achieves near-lossless generation quality and substantial efficiency gains. TELEX achieves an $85.91\\times$ per-step decoding speedup compared to MOAI. On a single H200 GPU, we report an amortized time of 49.9 seconds per query for the decoding stage and an end-to-end time of 14.8 minutes per query. TELEX is the first open-source system to support end-to-end, non-interactive autoregressive LLM inference under FHE.",
      "published": "2026-12-27T15:18:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.43682v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43682v1",
      "categories": [
        "cs.CR",
        "cs.AI"
      ]
    },
    {
      "title": "IAU-Bench: A New Benchmark Towards Fine-Grained Industrial Anomaly Understanding with Multimodal Large Language Models",
      "authors": [
        "Dongqing Liu",
        "Mengshi Qi"
      ],
      "abstract": "As industrial inspection moves toward flexible quality control, detecting abnormality alone is often insufficient. A useful inspection model should understand what is abnormal, where the evidence appears, and how the defect affects the inspected object, so that anomaly decisions are grounded in object-specific visual evidence. Existing industrial anomaly resources mainly support recognition/localization protocols or evaluation-only question answering, leaving understanding-oriented supervision and automatic evaluation misaligned. To bridge this gap, we introduce IAU-Bench, a new training-and-evaluation dataset for Industrial Anomaly Understanding. In this dataset, each example pairs a normal reference with a query image and asks a multiple-choice question about anomaly evidence, object context, or defect implications. In total, IAU-Bench contains 91,308 questions over 111 object categories and 362 defect categories, with answer labels and four-stage inspection traces. Based on IAU-Bench, we post-train Qwen3-VL-8B-Instruct into Anomaly-IAU-8B with supervised fine-tuning and rule-based Group Relative Policy Optimization (GRPO). Anomaly-IAU reaches 90.2/67.2 accuracy/BERTScore-F1 on IAU-Bench and 84.20 average accuracy on MMAD, with gains concentrated on defect analysis, description, localization, and object-level reasoning. These results show that anomaly understanding supervision helps models move from defect detection to evidence-grounded industrial judgment and remains effective on an external benchmark.",
      "published": "2026-12-27T15:15:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.43678v1",
      "pdf_url": "https://arxiv.org/pdf/2612.43678v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    }
  ]
};
