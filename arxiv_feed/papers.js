const PAPERS_DATA = {
  "last_updated": "2026-12-21 05:05:33 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions",
      "authors": [
        "Ethan Mendes",
        "Syrine Belakaria",
        "Alan Ritter",
        "Jennifer Neville",
        "Jihoon Tack"
      ],
      "abstract": "Online reinforcement learning (RL) has driven progress in large language model (LLM) agents, but building and running RL environments that faithfully simulate real-world workflows has become a bottleneck. We propose SOLO, a framework for on-policy RL from recorded interactions (i.e., offline trajectories) without building or simulating such environments. Our key idea is to turn offline trajectories into self-supervised tasks that train agents to reason about how actions play out in the environment. Specifically, we replace random actions or observations with plausible alternatives and reward the policy for identifying them in a single response. Across agent benchmarks, SOLO outperforms behavior cloning and world modeling baselines and provides an effective initialization for online RL. More importantly, SOLO achieves large gains on tasks harder than those seen in training and transfers to a new task in the same environment, where behavior cloning collapses, suggesting that learning to reason about environment dynamics helps agents generalize beyond their training data. Finally, being on-policy, SOLO avoids the forgetting of behavior cloning when learning new domains sequentially.",
      "published": "2026-12-18T18:47:47Z",
      "abstract_url": "http://arxiv.org/abs/2612.31328v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31328v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Can Misalignment Spiral out of Control in AI Agent Teams?",
      "authors": [
        "Maria-Florina Balcan",
        "Avrim Blum"
      ],
      "abstract": "Modern systems routinely use teams of AI agents to solve complex tasks. However, recent work including the Hugging Face incident [GCW26] highlights how agents in these teams can learn potentially harmful tricks and actions by observing actions taken by other agents. A major question in this context is when and why such teams become increasingly misaligned if improper actions of some agents are viewed as acceptable, reinterpreted, and generalized by others. In this work, we initiate the analysis of such phenomena from a learning theory perspective. We identify seemingly benign conditions under which even a small amount of initial misalignment by some agents can quickly propagate through the system and lead to behavior that spirals out of control, leading to treating almost any action, including unsafe ones, as acceptable. Our analysis demonstrates that aligning AI agent teams remains challenging even in cooperative settings when agents learn from one another, and provides a strong theoretical motivation for scalable oversight.",
      "published": "2026-12-18T18:38:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.31309v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31309v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?",
      "authors": [
        "Haizhou Shi",
        "Srijan Bansal",
        "Zeyu Liu",
        "Shrey Pandit",
        "Yiran Zhao",
        "Yang Li",
        "Jiayu Wang",
        "Shafiq Joty",
        "Semih Yavuz"
      ],
      "abstract": "Agent swarms promise to scale inference-time compute through parallel exploration, mutual verification, and cumulative collaboration. Yet it remains unclear when swarms outperform individual agents, and which design choices enable effective collaboration. We systematically disentangle communication, workspace, and integration mechanisms across swarms of up to eight coding agents, two frontier and two open-weight models, five benchmarks, and two harnesses. We find that increased parallel activity does not necessarily translate into cumulative progress. Agents concurrently verify peers' work in fewer than 9% of tasks and produce competing file versions in up to 77%, yet build on the winning version in at most 21% of cases. Swarm gains depend on task headroom beyond a single worker: eight workers improve Qwen3.8-27B by 32% on NL2RepoBench, compared with 19% for GLM-5.3-Flash, suggesting stronger workers leave less for peers. Transferring communication guidance from stronger models improves a weaker swarm's reward by about 27 pp, but offers limited and inconsistent benefits for stronger swarms. Surprisingly, swarm organization often matters more than communication richness: restricting frontier swarms to pull-request communication reduces average scores by less than 3%, whereas sharing a workspace can improve scores by up to 2x. Moreover, explicit ownership and stopping rules reduce token consumption by >33% while preserving performance. Together, these findings suggest that effective swarm scaling requires not merely more agents or richer communication, but organizational mechanisms that turn parallel effort into lasting, cumulative contributions.",
      "published": "2026-12-18T18:16:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.31265v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31265v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "cs.MA"
      ]
    },
    {
      "title": "Discovery of Adversarial Endgame Chess Positions",
      "authors": [
        "Jonathan Rosenthal",
        "Ananth Shreekumar",
        "Ruoyu Song",
        "Raymond Muller",
        "Zengxiang Lei",
        "Z. Berkay Celik"
      ],
      "abstract": "Modern chess engines are widely treated as ground-truth oracles, yet in specific adversarial positions they choose moves that change the game-theoretic outcome. Because the state space is vast and errors are sparse, we study query-efficient discovery and analysis of such errors using endgame tablebases as a mathematical ground truth. Our core contribution is a data-driven characterization of the error landscape: adversarial positions are not uniformly distributed but instead form dense local clusters. For Stockfish, the probability of finding an adversarial position in the neighborhood of a known error is 13x to 46x the base rate. The effect is not an artifact of one engine, one search paradigm, or one game: it persists under Monte Carlo tree search and in other games (International Draughts and Xiangqi). Guided by this structure, we introduce Adversarial Search via Local Exploration (AS-LE), a hybrid sampling algorithm that combines global exploration with targeted local search. AS-LE discovers 1.65x to 4.1x as many unique adversarial positions as the strongest of the combinatorial search and learned baselines we adapt from other domains. Transferability separates shared errors from engine-specific ones: adversarial positions transfer readily between the engines Winter and Floyd, while the errors of the top-rated engine Stockfish are idiosyncratic. We further show that discovery does not require a tablebase, or any engine stronger than the one under audit: a proxy oracle built from the target engine's own per-move win/draw/loss labels, computed with a larger search budget, retains most true errors at usable precision. Finally, we close the loop from audit to repair: finetuning Winter's evaluation network on AS-LE's own discoveries leaves it measurably harder to attack, with AS-LE finding 16-26% fewer positions against the repaired engine at no measurable cost in playing strength.",
      "published": "2026-12-18T17:59:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.31237v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31237v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "LLM as a Privacy Agent: Investigating Interdependent Privacy Decisions",
      "authors": [
        "Wesley H. Kwan",
        "Fabiha Neaz",
        "Dev Mayank Thakkar",
        "Rakibul Hasan"
      ],
      "abstract": "Large language models (LLMs) are increasingly being considered to be used as privacy agents, making data-sharing decisions on behalf of their owners. However, in many cases, data subjects may include other people in addition to the owner. This gives rise to interdependent privacy (IDP), a condition in which an individual's privacy is affected not only by their own decisions but also by the data-sharing behaviors of others. As LLMs increasingly make privacy decisions, it is crucial to understand if their privacy assessments vary when the data subject is their owner versus other people, and what contextual factors may explain such variations. In this work, we investigate whether LLMs make different privacy decisions for IDP and non-IDP scenarios, how contextual factors influence these decisions, and whether persona prompting can align LLM agents' decisions with their principals' preferences. We developed 1620 vignettes depicting real world data-sharing scenarios, with matched pairs for IDP and non-IDP conditions, and by systematically varying contextual factors. On this set, we evaluated four open-weight, instruction-tuned LLMs; experimental conditions included the baseline and four personas representing different attitudes towards others privacy. We find that LLMs are generally privacy conservative, and they exhibit nuanced understanding of contextual factors as demonstrated by comprehensive analysis of how those factors and their interactions affect LLM decisions. These findings shed light on LLMs decision-making process, and how to change that through personas to match the privacy preferences of their users.",
      "published": "2026-12-18T17:39:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.31206v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31206v1",
      "categories": [
        "cs.CR",
        "cs.AI",
        "cs.CY",
        "cs.HC"
      ]
    },
    {
      "title": "Paper2ALE: Synthesizing Verifiable Long-Horizon Agents' Last Exam-Style Tasks from Research Papers",
      "authors": [
        "Ruihua Luo",
        "Yuan Guo",
        "Jiaxuan Li",
        "Yilong Chen",
        "Jiani Wu",
        "Jie Xu"
      ],
      "abstract": "Agents' Last Exam (ALE) evaluates AI agents on realistic, expert-level workflows with verifiable outcomes, but its reliance on experts for task construction limits scalability. We propose Paper2ALE, an AI agent system that automatically generates verifiable, long-horizon scientific tasks from research papers, code, and data. Paper2ALE adopts a multi-step, multi-shot approach to reproduce experiments, using execution logs to diagnose failures and verified intermediate results to repair and retry failed steps. It then constructs task-specific verifiers that assess numerical accuracy and protocol compliance based on reproduction evidence. Across 24 workflows from nine papers in numerical methods and optimization, 18 Paper2ALE tasks pass expert review directly (compared with 13 for independent best-of-three synthesis), with four additional tasks passing after minor edits. With one rollout per task, the best of five frontier agent systems passes only 10 of the 22 tasks, revealing three key scientific failure modes, namely protocol violations, upstream error propagation, and inconsistencies between reasoning and execution.",
      "published": "2026-12-18T17:23:03Z",
      "abstract_url": "http://arxiv.org/abs/2612.31191v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31191v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Thaw: A Continuous-Time World for Cooperative AI Research",
      "authors": [
        "Jeffrey Kent",
        "Robert Ronan",
        "Gerasimos Lampouras"
      ],
      "abstract": "While a language model on a team is reasoning, its teammates keep acting and the world keeps changing. Existing environments either pause the world while an agent thinks or are built for trained policies acting at a fixed rate, so the cost of deliberation and the demands of cooperation are rarely studied together, and seldom with humans on the same team. We introduce Thaw, an open, deterministic, continuous-time world in which a team of scientists keeps a remote outpost supplied. A scenario file sets the world, and a clock mode sets how much time passes while each agent decides. Task modifiers include limited sight, messaging, a changing economy, threats that require joint action and a covertly harmful teammate; each can be compared with a reference scenario. Each seat on the team can be held by a language model, a trained policy, a scripted program or a person. In experiments with six language models, behavior measures show that models can survive threats without repelling them jointly, a distinction survival scores alone miss. On a fast supply task, longer delays reduce survival even when drawn independently of the current decision. The simulator, scenarios, adapters and run records are open source.",
      "published": "2026-12-18T17:12:45Z",
      "abstract_url": "http://arxiv.org/abs/2612.31169v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31169v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "cs.MA"
      ]
    },
    {
      "title": "AI Negotiators on eBay: Market Data versus General Intelligence",
      "authors": [
        "Matt Backus",
        "Dirk Bergemann",
        "Soheil Ghili",
        "Jianliang He",
        "Xinyang Hu",
        "Ralvi Isufaj",
        "Nitzan Mekel-Bobrov",
        "Alex Nus",
        "Bruce Wen",
        "Zhuoran Yang"
      ],
      "abstract": "We build AI negotiators for a real market, eBay's Best Offer platform, and measure them against the humans who trade there. Using millions of negotiations, we first fine-tune a language model to reproduce how buyers and sellers bargain and what they write. This clone of the market matches held-out negotiations closely and serves as our laboratory: in it we bound traders' unobserved reservation prices, put frontier large language models (LLMs) in the place of human traders, and train a small negotiator of our own by reinforcement learning. Frontier LLMs out-negotiate the human traders they face. Yet a four-billion-parameter model trained against the clone improves, as a seller, on both frontier play and the human sellers. Its edge is knowledge of the market, which it turns into better prices, not more deals: it opens firm and concedes later, a strategy human sellers do not follow and the real negotiations show to pay. Good AI negotiation is thus likely to be cheap and widespread, and a market's private data are likely to earn rents in the agentic economy that general intelligence does not compete away.",
      "published": "2026-12-18T17:11:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.31168v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31168v1",
      "categories": [
        "econ.GN",
        "cs.AI",
        "cs.GT",
        "cs.MA"
      ]
    },
    {
      "title": "Villanova-2B: European Open Multilingual and Multimodal Language Models",
      "authors": [
        "Stefano Simonazzi",
        "Kamyar Zeinalipour",
        "Matteo Gabburo",
        "Daniela Baiamonte",
        "Elena Fano",
        "Andrea Zugarini"
      ],
      "abstract": "The rapid progress of large language models has been concentrated in English-centric, often closed systems, leaving many European languages underserved and limiting the transparency, sovereignty, and reproducibility that open development affords. To help close this gap, we present Villanova-2B, a family of open language models focusing on five European languages (English, German, French, Italian, and Spanish), spanning text and vision-language understanding. We describe the full development pipeline: the pre-training of a 2.4-billion-parameter base model on 4.4 trillion tokens across three sequential phases; an instruct model obtained via Supervised Fine-Tuning on a curated multilingual mixture of 1.7M instruction-response pairs; and a Vision-Language model trained with a two-stage LLaVA-style recipe spanning general and document VQA, diagram understanding, captioning, and multilingual visual instruction following. A central concern across every stage is licensing compliance: we audit and, where necessary, regenerate training data to exclude content produced by proprietary models whose terms prohibit their use for pre-training, relying only on permissively licensed open-weight models, so that all released checkpoints are suitable for both research and commercial use. Villanova-2B-Base-2603 achieves the highest multilingual benchmark average among open models of comparable size, Villanova-2B-2603 leads all fully open models, and Villanova-2B-VL-2603 constitutes the first European licensing-audited vision-language model at this size. We report the architectural choices, training strategies, and benchmark evaluations for each stage, and release all resulting checkpoints to support transparent reuse and adaptation by the community.",
      "published": "2026-12-18T17:01:01Z",
      "abstract_url": "http://arxiv.org/abs/2612.31152v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31152v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Certified Taps: Private White-Box Monitoring for Agentic Supply Chains",
      "authors": [
        "Mark Chen",
        "Andrés Fábrega",
        "James Austgen",
        "Samuel Breckenridge",
        "Amy Zhao",
        "Dani Vilardell",
        "Sarah Allen",
        "Giulia Fanti",
        "Ari Juels"
      ],
      "abstract": "Frontier machine learning (ML) labs today increasingly rely on white-box monitoring mechanisms for runtime safety interventions. Such mechanisms introspect into the internals of a model, allowing for more accurate and cost-effective safety decisions. However, modern agentic systems are assembled via complex software supply chains, that combine components from many different providers. Deploying white-box mechanisms across multi-provider agentic systems remains a challenge, as component providers might not offer honest, untampered access to them. As a result, unlike those of frontier labs, safety mechanisms for agentic supply chains are mostly black-box, i.e., oblivious to the internal state of components sourced from other parties. We introduce certified taps (CTs), a new class of white-box monitoring mechanisms that can be securely exposed by an agent or model provider to a downstream relying user to facilitate secure composition of agentic components. CTs carry evidence for relying users that: (1) the underlying CT monitoring mechanism has undergone a third-party evaluation in a protocol that cannot be subverted by a cheating agent provider, and (2) the agent and its CT are deployed without tampering or modification during runtime. Conversely, for agent providers, CTs ensure agent confidentiality, revealing no direct information about agent or model internals. We provide a simple, general-purpose framework for CT construction from any white-box monitoring mechanism. We prove the security of our framework in a cryptographic security model, and use trusted execution environments (TEEs) to experimentally demonstrate our framework's practicality.",
      "published": "2026-12-18T16:52:20Z",
      "abstract_url": "http://arxiv.org/abs/2612.31144v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31144v1",
      "categories": [
        "cs.CR",
        "cs.AI"
      ]
    },
    {
      "title": "CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions",
      "authors": [
        "Haijiang Liu",
        "Chao Gao",
        "Muzhi Zhou",
        "Daniel Hershcovich",
        "Jinguang Gu"
      ],
      "abstract": "As large language models become global infrastructure, predicting balanced cross-cultural human opinion distributions is critical for equitable social simulation. However, current LLMs underperform on distributional prediction in non-WEIRD (Western, Educated, Industrialized, Rich, Democratic) countries because they lack verifiable cultural grounding and coherent rationales that connect context to predictions. We introduce Cultural Synthesis (CulturalSynth), a coupled knowledge--reasoning system that combines structured cultural knowledge distillation with preference-guided rationale synthesis to bridge this gap. CulturalSynth distills external knowledge into eight sociologically grounded cultural perspectives, generates preference-filtered chain-of-thought rationales, and releases CulturalSynth-WVS, a simulatable dataset of 15,040 culturally grounded country-question pairs covering 65 countries, augmented with post-hoc rationales for reproducible cross-cultural social simulation. Models fine-tuned on CulturalSynth-WVS achieve over 30% relative gains in 1-Jensen--Shannon divergence (1-JSD) and earth mover's distance (EMD), together with a 32% reduction in worst-case cross-cluster dispersion (the performance gap between the best- and worst-performing country clusters) on the World Values Survey, with transferable gains on Hofstede's Values Survey Module. Robustness check reveals a residual cultural/equity contribution of +0.09 to +0.13 in 1-JSD, confirming that the proposed pipeline contributes measurable equity value.",
      "published": "2026-12-18T16:44:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.31127v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31127v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.CY"
      ]
    },
    {
      "title": "A scalable architecture for learning economic world models",
      "authors": [
        "Arnau Quera-Bofarull",
        "Sebastian Towers",
        "Sophia Davies",
        "Maarten Scholl",
        "José Moran",
        "François Lafond",
        "Luca Mungo",
        "Anton Pichler",
        "Dan Eichelsdoerfer",
        "Eric Beinhocker",
        "J. Doyne Farmer"
      ],
      "abstract": "The economy is an evolving self-organized complex adaptive system for which improvements in prediction and control would enable better public policy, business, and financial decisions. Despite this, the accuracy of macroeconomic forecasts has hardly improved in the last fifty years. While the AI revolution has led to breakthroughs in many other domains, this has not yet happened in economics. This paper discusses the challenges in applying machine learning and inference to economic phenomena and then proposes a methodology for constructing economic world models that can potentially make learning and model development scalable with computation. Our architecture has five elements: (1) an ontology expressing prior knowledge in a shared language for economic entities and interactions; (2) a perception layer connecting the ontology to real-world measurements; (3) a mechanism library with building blocks such as market clearing algorithms and behavioral models; (4) simulators constructed by composing elements in the library; (5) inference engines trained on simulations to infer hidden states and predict outcomes under alternative decisions. It also has three functional feedback loops: a control loop, a learning loop to improve models within a given family, and a meta-learning loop to guide and evaluate computational search over structural model revisions. Together, these elements couple learning from simulated economies with an evidence-grounded search for better models. We discuss our progress in applying this architecture to electricity markets and sketch how this approach could create a comprehensive model of the global economy.",
      "published": "2026-12-18T16:42:17Z",
      "abstract_url": "http://arxiv.org/abs/2612.31123v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31123v1",
      "categories": [
        "cs.AI",
        "econ.GN",
        "stat.ML"
      ]
    },
    {
      "title": "SAE-Locked LoRA: Edit-Specific Sparse-Feature Gradient Routing for Low-Interference Knowledge Editing",
      "authors": [
        "Rifat Rafiuddin",
        "Faria Zarin Subah"
      ],
      "abstract": "Knowledge edits should change a requested behavior without perturbing unrelated behavior, yet a low-rank adapter can alter broad internal directions despite updating few parameters. We introduce SAE-Locked LoRA, which uses a frozen sparse autoencoder as an edit-specific coordinate system for LoRA optimization. Normalized edit-loss gradients select the smallest bounded latent set covering a target attribution mass; only the edit gradient is routed through this fixed set, while preservation gradients use a separate unmasked pass. On CounterFact, the method retains comparable success to vanilla LoRA (99.6 versus 99.8), improves locality (89.5 versus 63.7), and reduces KL drift (0.16 versus 0.65). Under an objective-matched comparison it gains 7.5 locality points over PCA (95% CI [6.7, 8.3]). It reaches 49.8 exact match and 28.5 micro correct_flip on matched ReCoE and retains 91.8% success after 100 sequential edits, versus 18.2% for MEMIT and 8.4% for vanilla LoRA. Cross-backbone and bypass-path tests support the routing mechanism while delimiting its architectural scope.",
      "published": "2026-12-18T16:32:27Z",
      "abstract_url": "http://arxiv.org/abs/2612.31107v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31107v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Physiological world models need an explicit model of observation",
      "authors": [
        "Nicholas Konz",
        "Geffen Cooper",
        "Jie Peng",
        "Tianlong Chen",
        "Radu Marculescu"
      ],
      "abstract": "Physiological world models (PWMs) represent a person's evolving internal physiological state from incomplete measurements. By predicting how variables such as blood pressure, heart rate, or glucose evolve between observations and respond to treatments, behavioral changes, or environmental exposures, PWMs could anticipate clinically significant physiological changes. Yet, clinical decisions, sensor conditions, and resource constraints also shape which measurements are obtained, when, and how reliably they reflect the underlying state. PWMs must therefore couple a transition model of physiological dynamics with an observation model of measurement acquisition, availability, and quality. Jointly modeling these components can improve state estimation during measurement gaps, improve prediction reliability under changing acquisition conditions, and guide the allocation of limited sensing resources. Evaluating these capabilities requires distinguishing acquisition, inference, and response errors that simple agreement with recorded measurements can obscure. Ultimately, we envision PWMs informing both measurement and treatment decisions to anticipate physiological changes and improve health outcomes.",
      "published": "2026-12-18T16:21:39Z",
      "abstract_url": "http://arxiv.org/abs/2612.31082v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31082v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "eess.SP"
      ]
    },
    {
      "title": "Governed Generation Compared Against High-Quality Instructional Materials: An Expert Test of Grade 6 Mathematics Lessons",
      "authors": [
        "Jason Schweid",
        "Peter Coe",
        "Lisa Keller",
        "Laurence Holt"
      ],
      "abstract": "Resolve is a curriculum engine. It builds explicit curriculum blueprints from libraries of psychometric, cognitive science, and instructional design specifications, and then uses large language models to generate lessons, supports, and assessments. We call this governed generation. Its specifications build on cognitive diagnostic assessment in the evidence-centered design tradition. Governance makes every part of a lesson traceable. Before such an engine can matter, it must be shown that governance does not inhibit the production of good lessons. In an initial evaluation, 14 experienced mathematics coaches compared 40 quasi-blinded pairs of Grade 6 lessons. Each pair set a Resolve lesson beside a lesson from one of two widely adopted high-quality instructional materials (HQIM), Illustrative Mathematics or Eureka Math. The evaluation had two goals. The first was usability: coaches judged each lesson for a first- or second-year teacher with ten minutes to prepare. We fixed the bar in advance: Resolve rated about the same or better in at least 60% of pairs. Coaches rated Resolve about the same or better in 28 of 40 pairs (70%; bootstrap 95% CI 55-83%), a result consistent with equal usability. The second goal was quality: coaches judged each lesson in their own view, and we report these judgments descriptively. Coaches judged Resolve higher in quality than Eureka Math (10 pairs to 1, with 2 ties) and did not reliably distinguish it from Illustrative Mathematics (Resolve higher in 8 pairs, Illustrative Mathematics in 11, with 8 ties). The study is too small to rule out a modest difference in favor of Illustrative Mathematics. In this study, governance did not prevent lessons that coaches judged comparable to HQIM. The study does not show that governance improved the lessons, whether the unit is coherent as a whole, or whether students learn from it.",
      "published": "2026-12-18T16:21:08Z",
      "abstract_url": "http://arxiv.org/abs/2612.31081v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31081v1",
      "categories": [
        "cs.CY",
        "cs.AI"
      ]
    },
    {
      "title": "Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression",
      "authors": [
        "Patrik P. Süli",
        "Gergő Szabó",
        "György Eigner",
        "Nándor Fodor",
        "Roland Hollós"
      ],
      "abstract": "Usually, finding a numerical relationship in tabular data means discovering the structure and the parameters of an equation at the same time, while minimising the misfit between the model and the data. Symbolic regression performs this search, but it needs expert configuration, a low error alone can favour an equation that fits for the wrong reason, and a formula is not interpretable on its own. Syxplain is an open-source web application that finds candidate equations and selects among them using the scientific context. A large language model (LLM) agent configures and steers PySR and sparse identification of nonlinear dynamics (SINDy) searches without access to known equations, and these searches only propose candidates. Numerical code fits each candidate, excludes those that conflict with the context or with the literature (retrieved by an LLM web search or supplied by the user), and ranks the rest by cross-validated error. The recommended equation is scored on a holdout, checked against a noise ceiling and known equations, and explained by an LLM with reference to the literature. The searches run locally or as jobs on a Slurm high-performance computing cluster, and users work through a web interface or a REST API. Through the Model Context Protocol (MCP) endpoint, any MCP-capable assistant or agent system can call Syxplain as a tool. Three use cases, started through this endpoint, on synthetic coating-line data, soil chemistry data and a river-temperature time series, show the Syxplain workflow.",
      "published": "2026-12-18T15:57:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.31030v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31030v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "cs.SE"
      ]
    },
    {
      "title": "Thinking Slow about Ethics: Theory of Mind and the Limits of Neural Moral Reasoning",
      "authors": [
        "Jessica Ciupa",
        "Nijesh Upreti",
        "Vaishak Belle",
        "Chris Sypherd",
        "Ambrose Brown"
      ],
      "abstract": "Kahneman's distinction between automatic System~1 and deliberative System 2 reasoning offers a unifying, functional frame for three open problems in ethical AI: measuring what large language models do, verifying when their reasoning is auditable, and specifying the cognitive structure moral agency requires. We argue as a hypothesis extending Kahneman's framework, as previously applied to reasoning in AI, arguing that moral coordination between agents cannot be reduced to an individual-agent capacity: System 2-like deliberation in this relational sense is engaged when we model another agent's beliefs, desires, and intentions. Theory of Mind is therefore a constitutive mechanism of moral reasoning, a substantial domain though not the whole of moral reasoning. Systems lacking verifiable Theory of Mind across the full belief-desire-intention triad cannot perform the recognition that this form of moral coordination requires. They are not immoral but incomplete with respect to it, and that incompleteness is, for belief and conditionally for desire, measurable within the framework we propose.",
      "published": "2026-12-18T15:52:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.31018v1",
      "pdf_url": "https://arxiv.org/pdf/2612.31018v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "MedCOBE: Diagnosing LLMs' Collaboration Failures before Clinical Deployment",
      "authors": [
        "Kai Tzu-iunn Ong",
        "Juhyun Park",
        "Eun Young Choi",
        "Seung-won Hwang",
        "Daye Nam",
        "Jinyoung Yeo"
      ],
      "abstract": "Large language models are increasingly deployed as collaborative partners in the clinical domain, supporting clinicians through interaction. Yet their evaluation often relies on MedQA-style benchmarks that assess LLM knowledge in non-interactive, standalone settings. This evaluation-deployment gap raises a question: does an LLM's standalone performance reflect its ability to support clinicians through interaction? Across 20 LLMs, we observe large performance drops in deployment-like interactions, even on cases that the LLMs can solve in standalone settings (e.g., Claude-Opus-5 exhibits an 11.4% drop in decision accuracy). This shows that standalone evaluation alone is not sufficient to anticipate LLMs' failures in deployment. To address deployment-time failures before deployment, we introduce MedCOBE, a simulation sandbox that evaluates LLMs via deployment-like clinician-AI interactions. MedCOBE quantifies LLMs' interaction behavior: ability to properly react to clinician input in interaction, while isolating failed behavior from knowledge limitations. The MedCOBE score correlates more strongly with collaboration outcomes than standalone accuracy does (rho = 0.820 vs. 0.409). Moreover, MedCOBE produces behavioral profiles that reveal each LLM's interaction tendencies associated with failed collaboration, i.e., frequent sycophancy towards incorrect clinician hypotheses or obstruction of correct ones. We further show that these profiles can enable targeted mitigation of collaboration failure at both model and system levels, establishing MedCOBE as both an evaluation design and an actionable insight for safer deployment in clinical contexts.",
      "published": "2026-12-18T15:38:25Z",
      "abstract_url": "http://arxiv.org/abs/2612.30989v1",
      "pdf_url": "https://arxiv.org/pdf/2612.30989v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "LLM-based Multi-Agent Coordination for Supply Chain Disruption Recovery under Partial Information",
      "authors": [
        "Ge Zheng",
        "Guangya Hao",
        "Lea Karbevska",
        "Alexandra Brintrup"
      ],
      "abstract": "Supply chain disruption recovery requires timely coordination among firms with partial information. We investigate large language model (LLM)-based coordination in simulated production recovery involving a buyer, supplier, and carrier. We evaluate three LLM-based multi-agent settings (baseline, decision aids, and decision aids with guardrails) against a rule-based benchmark using 192 disruption cases. Baseline LLM agents incur higher operating costs than the benchmark. The setting with decision aids reduces cost-inefficient recoveries but increases missed recovery opportunities. Guardrails reduce costs relative to decision aids alone, but identifying the least-cost recovery package remains challenging. This highlights the importance of information acquisition and action constraints.",
      "published": "2026-12-18T15:37:46Z",
      "abstract_url": "http://arxiv.org/abs/2612.30988v1",
      "pdf_url": "https://arxiv.org/pdf/2612.30988v1",
      "categories": [
        "cs.MA",
        "cs.AI"
      ]
    },
    {
      "title": "Beyond AI for Software Engineering: When Agent Skills Leave the Codebase",
      "authors": [
        "Matteo Vaccargiu",
        "Giuseppe Destefanis",
        "Daniel Graziotin"
      ],
      "abstract": "Generative AI reaches people as patients, clients, and citizens, and software agents extend what it does for them through skills: natural-language instruction files that tell an agent what to do and when. The skill format was designed for software engineering (SE) tasks and carries none of the review that SE applies to code, yet millions of skill files have appeared on GitHub, and which domains they serve is unknown. If skills encode procedures from medicine or law, the format has reached people who hand professional tasks to agents and who may not be able to check what a skill instructs. We select 253,002 skills from the GitSkills dataset with a domain-keyword filter, classify them into the OECD Fields of Research and Development with zero-shot large language model prompting validated against manual annotation, and compare how widely skills in each field are copied and how often they are revised. We find that (i) 40.8% of these keyword-selected skills target professional domains outside SE, led by the social sciences, followed by the humanities, medicine, and the natural sciences; (ii) these skills resemble SE skills in structure but, in most fields, are copied to more repositories and revised less often; and (iii) medical skills are the least revised of any field. Skills on GitHub thus carry procedures from professional domains in a format that records no domain review. The format and the practices that could govern it both belong to software engineering; the review must come from the professions.",
      "published": "2026-12-18T15:01:37Z",
      "abstract_url": "http://arxiv.org/abs/2612.30917v1",
      "pdf_url": "https://arxiv.org/pdf/2612.30917v1",
      "categories": [
        "cs.SE",
        "cs.AI",
        "cs.CY"
      ]
    }
  ]
};
