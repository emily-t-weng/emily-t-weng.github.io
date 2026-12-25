const PAPERS_DATA = {
  "last_updated": "2026-12-25 05:36:34 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Ramulus: A Multi-Agent System for Sustained Research, from First Idea to Closure",
      "authors": [
        "Guanlin Mo",
        "Kangke Cheng",
        "Hu Ding"
      ],
      "abstract": "Hard research problems are solved over the long term. A question is posed, partial results accumulate over years, and the line of research ends only when the question is closed. Agents built on large language models can now prove research-level theorems, but one agent covers only a short part of such a line: its judgment degrades over a long session, and its work ends with the session. Here we present Ramulus, a multi-agent system for sustained research. Ramulus keeps each line of research in a tree of claims that an ordinary program maintains, so the research continues from one agent to the next and from one campaign to the next. Ramulus determined the worst-case stretch factor of planar Delaunay triangulations, a problem that had been open for nearly four decades. The best known bounds were 1.5932 from below and 1.5949 from above. Ramulus proved in two different ways that the value is exactly 1.5934986... The first proof took two campaigns: one found a candidate for the exact value, together with constructions that approach it from below, and the next started from its claims and proved the value. The second proof works directly on the triangulations, without the chains of disks through which the best bounds had been proved since 2011. We have checked both proofs, and their numerical steps are verified with interval arithmetic. Ramulus also starts lines of research. From one paragraph that describes a topic, it poses research questions and assesses the impact, novelty and feasibility of each question after a first attempt to answer it. A campaign on one of these questions produced a complete study that certifies, query by query, what a dense retrieval index cannot retrieve. Together, these results span every stage of a line of research, from the first idea to closure.",
      "published": "2026-12-24T18:57:07Z",
      "abstract_url": "http://arxiv.org/abs/2612.41435v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41435v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning",
      "authors": [
        "Abdelrahman Elsayed",
        "Ahmed Heakl",
        "Abdelrahman Shaker",
        "Fahad Khan",
        "Salman Khan"
      ],
      "abstract": "Large language models (LLMs) can explain an algorithm far better than they can execute it themselves in text. Instead, we ask the LLM to write a single step of the algorithm into the weights of a block, and a looped transformer repeats the block as many times as the input needs. We call this looped weight-space programming. On Maze-Hard, a written transformer with 20K weights solves 100% of the test mazes, yet gradient descent on the same architecture solves 0%. Even with a 16x wider variant, trained with more computation than the strongest trained baselines, it still solves 0%. Because the loop repeats a single deterministic step, the written weights generalize far beyond the sizes they were checked on, up to a 100,000 x 100,000 maze. The same recipe carries to eight more benchmarks, where the written transformers reach 100% for only 1 to 37 US dollars in tokens each. We hope this work will encourage the use of written transformers as known solutions for testing optimization and interpretability methods. Code and weights are available at https://github.com/mbzuai-oryx/LoopedWSP.",
      "published": "2026-12-24T18:56:31Z",
      "abstract_url": "http://arxiv.org/abs/2612.41432v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41432v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution",
      "authors": [
        "Shabnam Hassani",
        "Amin Nikanjam",
        "Soroosh Shahtalebi"
      ],
      "abstract": "Large language models are highly sensitive to prompt design, motivating reflective optimization methods that automate prompt refinement. Recent approaches such as GEPA use natural-language reflection to diagnose failures and propose prompt mutations. However, practical optimization often involves competing objectives, such as maximizing task accuracy while minimizing inference cost. We propose Multi-Objective GEPA (MO-GEPA), which extends GEPA's Pareto-based optimization with Pareto-aware candidate selection and a diversity-aware archive to discover and retain distinct accuracy--cost trade-offs. Unlike cost-aware methods such as MO-CAPO, which rely on template-based crossover and rephrasing, MO-GEPA generates mutations through reflection on execution feedback. Evaluations across three tasks and two open-weight models show that all three MO-GEPA variants achieve better noisy R2 (nR2) and optimistic and pessimistic hypervolume than MO-CAPO and NSGA-II-PO in five of six model--dataset settings. The diversity-aware archive retains 36% fewer prompts than the full candidate-pool front while preserving 99.2% of its training-set hypervolume on average. Its selected prompts also remain non-dominated on test data in 12 of 18 runs, compared with 7 for the Pareto-based variant. Furthermore, selecting the highest-accuracy prompt from each front achieves accuracy within 0.03 of single-objective GEPA at 2.3-9.2x lower inference cost. These results highlight the potential of reflective prompt evolution for multi-objective optimization and demonstrate the value of diversity preservation in producing compact, practical accuracy--cost trade-offs.",
      "published": "2026-12-24T18:55:17Z",
      "abstract_url": "http://arxiv.org/abs/2612.41428v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41428v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Memory in the Last Place: Stored Records for Coding Agents with a Bounded Net Loss",
      "authors": [
        "Mehmet Iscan"
      ],
      "abstract": "Large language model (LLM) coding agents retrieve records of earlier issues as memory. An unsuitable record can make an agent fail tasks it would solve alone. For agents with memory, known guarantees hold in expectation or with high probability, not in every run. In this study, a last-place memory rule with a prepaid loss account is developed. The LLM first works without memory. Only when all its attempts fail the tests is one record placed in a clean context for a last attempt, kept only if it passes. Last attempts share an account, whose budget covers the cost and worst-case harm of each until a person or hidden tests assess it. The rule was evaluated offline on outputs of Qwen3.5-4B and Qwen2.5-1.5B for 274 faulty MBPP+ and 108 HumanEvalFix functions. To test the gain on MBPP+, the larger LLM was given constructed records with the repair. Over another retry, the last attempt gained a net 0.461 solved functions per failed one (95% CI 0.346 to 0.576). Records only describing the fault gave the smaller LLM no such significant gain. To test the harm, it was given incorrect patches that tests mostly rejected. Any loss against stopping was below 0.05, but against another retry it was 0.082. In 400 streams replayed from 16 HumanEvalFix functions with incorrect patches that pass tests, a budget of 5 held the maximum net loss of the larger LLM to 4.0 functions, against 30.8 without one. Three properties are proved for any record, if assessments are correct, cost and harm are bounded, and no issue affects another. A solution that passed the tests is never replaced. While the budget lasts, even an oracle selector of the same retry or last attempt gains at most the cost of one per failed issue over making both, apart from test errors. In every run, the net loss of last attempts stays within the budget. Memory can add solutions within a preset loss limit, without learning which records to trust.",
      "published": "2026-12-24T18:43:14Z",
      "abstract_url": "http://arxiv.org/abs/2612.41406v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41406v1",
      "categories": [
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "DemenCare: Caregiver-Centric Metrics and Pilot Evaluation for Informal Dementia Caregiver Support",
      "authors": [
        "Tyler Morris",
        "Carter Whitworth",
        "Jennifer Martindale-Adams",
        "Linda O. Nichols",
        "Sharon Bowland",
        "Yunhe Feng",
        "Xiaopeng Zhao",
        "Wenjun Zhou"
      ],
      "abstract": "Informal caregivers of persons with Alzheimer's disease and related dementias often need timely, practical, and emotionally supportive guidance, yet existing large language model (LLM) evaluations for healthcare primarily emphasize clinical correctness, retrieval faithfulness, or general text quality. These criteria are necessary but insufficient for dementia caregiver support, where a response may be factually accurate while still being too abstract, emotionally insensitive, difficult to understand, or unrealistic for home-based care. We introduce DemenCare, a caregiver-centric evaluation framework with pilot human evaluation for assessing LLM-generated educational support for informal dementia caregivers. DemenCare defines ten metrics across five categories: safety, actionability, empathy, clarity, and grounding. We conduct two human rating studies comparing peer-written and LLM-generated answers to informal caregiver questions. The results show that AI-generated responses generally receive higher ratings than sampled peer-written responses on most dimensions. Additionally, we find that grounding alone does not guarantee stronger empathy, redirection, or crisis-sensitive support. In particular, retrieval-augmented generation (RAG) answers score higher than baseline LLM answers on reading level and are otherwise rated similarly, with no gain in empathy or redirection. DemenCare provides a literature-informed candidate metric set, an operational scoring rubric, and pilot evidence about its use for developing and auditing AI systems for informal dementia caregiver support, without implying readiness for autonomous clinical deployment. The present evaluation covers 45 answers spanning 25 unique caregiver questions and should be read as hypothesis-generating rather than as a comprehensive benchmark.",
      "published": "2026-12-24T18:00:43Z",
      "abstract_url": "http://arxiv.org/abs/2612.41344v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41344v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.HC"
      ]
    },
    {
      "title": "CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps",
      "authors": [
        "Mingzhi Zhang",
        "Weijian Luo",
        "Tianyang Hu",
        "Jun S. Liu"
      ],
      "abstract": "Continuous diffusion language models (CDLMs) offer a promising approach to parallel text generation through iterative denoising. At inference time, a sampler turns the model's predictions into text, typically by simulating a probability-flow ODE. However, even accurate integration can produce incompatible combinations of individually plausible tokens when the model underestimates their dependence. We introduce CDLM-Solver, a training-free sampler that produces significantly better text from the same pretrained models with far fewer function evaluations (NFEs). By extrapolating changes in the model's predictions, CDLM-Solver strengthens feedback between positions. In a simple two-token model, we show how this feedback exploits learned dependencies. When the model is still undecided, feedback can strengthen a preference for a compatible pair while weakening one for a mismatched pair. By measuring how strongly positions influence one another, we identify a narrow range of noise levels in which to concentrate network evaluations for few-step generation. On LangFlow-OpenWebText, CDLM-Solver generates 1024-token passages in just 16 NFEs, running 45 times faster than 1024-step native sampling while more than halving generative perplexity at higher within-sample entropy. Blind LLM evaluations also favor CDLM-Solver over native sampling on both OpenWebText and LM1B. CDLM-Solver further transfers to FLM and two additional in-house CDLMs.",
      "published": "2026-12-24T17:59:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.41338v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41338v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "NumericBridge: Mitigating Numerical Discrepancies in Existing GPU and NPU Stacks at Scale",
      "authors": [
        "Xinyuan Xie",
        "Zheng Yu",
        "Ruijie Zhang",
        "Yibo Feng",
        "Peizheng Yuan",
        "Yexing Zhang",
        "Xinfei Deng",
        "Shuncai Wang",
        "Liang Zhang",
        "Tian Ding",
        "Xiang Li",
        "Bingyi Jing",
        "Benyou Wang"
      ],
      "abstract": "Moving large language models between existing GPU and NPU stacks can change their predictions and parameter updates. For AI infrastructure engineers, reproducing, diagnosing, and fixing these discrepancies across software versions can be time-consuming. Users with limited NPU experience may be unsure what to change when their results differ from a GPU baseline. We introduce NumericBridge, an open-source framework for diagnosing and mitigating numerical discrepancies across inference, supervised fine-tuning, and reinforcement learning. Given a single natural-language request, an agent can autonomously adapt both environments, run experiments, identify the cause, implement and verify a fix, and draft an upstream pull request. We also establish an open community where developers extend shared cases with new measurements, tests, and fixes that agents can reuse in later investigations. By December 2026, the NumericBridge community had documented 1,109 cases, 677 issues, and 279 validated repairs. Contributors had also submitted 45 pull and merge requests to 21 upstream projects, with three already merged.",
      "published": "2026-12-24T17:56:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.41334v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41334v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "CADFlow: Evaluating Multimodal Agents on Productivity Tasks via Professional CAD Workflows",
      "authors": [
        "Yuchi Wang",
        "Xinyu Fang",
        "Rongyao Fang",
        "Tiancheng Gu",
        "Weihao Yu",
        "Xilin Wei",
        "Yizhou Wang",
        "Dayiheng Liu",
        "Hongsheng Li",
        "Shuai Bai"
      ],
      "abstract": "Multimodal large language models are increasingly deployed as agents for professional work, making it essential to evaluate whether advances in their capabilities translate into reliable completion of workflows traditionally carried out by human experts. We study this question through computer-aided design (CAD), a representative productivity domain that demands visual-spatial reasoning and long-horizon tool use while providing explicit constraints for reliable evaluation. However, existing CAD benchmarks largely focus on simple parts and isolated operations, leaving complete professional workflows underexplored. We therefore introduce CADFlow, a benchmark of 130 professional CAD assignments spanning five domains, from mechanical design and architecture to circuit and PCB design. Each assignment pairs a detailed engineering brief with heterogeneous materials, such as drawings, specifications, and existing native CAD projects, requiring agents to coordinate interdependent operations in native CAD environments to deliver a coherent design. To evaluate these open-ended deliverables, we combine programmatic checks of explicit constraints with independent agent inspection, scoring functional correctness, engineering quality, and visual quality separately. Experiments across twelve frontier (M)LLMs show that even the strongest agent reaches only 71.93 out of 100, and most score below 50. While current models can often construct plausible basic geometry, they struggle to maintain coherence across long-horizon workflows and satisfy professional assembly and manufacturing requirements.",
      "published": "2026-12-24T17:55:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.41332v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41332v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.CV"
      ]
    },
    {
      "title": "When Can a Disconnected Agent Act? Budgeted Policy Leases and Safe Abstention Under Stale State",
      "authors": [
        "Muralidhar Kurni",
        "Ramesh Krishnamaneni"
      ],
      "abstract": "An AI agent may plan offline without current authority to invoke tools. We study sound authorization under stale policy state using timebounded, authority-enforced predicate commitments (policy leases), not cached verdicts. Budgeted lease selection maximizes weighted certifiable ALLOW and DENY decisions under a flexibility floor; this objective is distinct from action continuation. For independent policy modules with tree-shaped task interactions, adaptive channel-factored inference (ACFI) computes exact messages while retaining feasible signature correlations. We establish exactness, structural complexity and certificate language boundaries. In nine synthetic configurations (108 timed runs), four exact solvers agree on root exact budget tables within each configuration. In one dense binary case semantic ACFI takes 50.25 ms versus 477.39 ms for explicit direct interface quotient (9.50-fold), but a matched factored kernel takes 30.84 ms. In a separate scripted-tool-proposal simulation (720 proposals across three episodes), budgeted leases certify 92 ALLOW and 183 DENY decisions with zero false authorizations under enforced commitments. Stale-cache authorization returns 136 false allows under paired attempted updates; blanket fail-closed admits none. The deny weighted episode yields no certified allows, exposing the difference between certification and continuation. Leases block 13 of 78 attempted policy updates. These results characterize a conditional authorization gate, not endto-end agent safety: no LLM, production agent, real tool execution or physical device is evaluated",
      "published": "2026-12-24T17:45:44Z",
      "abstract_url": "http://arxiv.org/abs/2612.41317v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41317v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers",
      "authors": [
        "Hossein Sholehrasa",
        "Xuan Xu",
        "Shahzad Raza",
        "Doina Caragea",
        "Muhammad Talha Shaukat",
        "Faiz Anwer",
        "Majid Jaberi-Douraki"
      ],
      "abstract": "The FDA Adverse Event Reporting System (FAERS) supports large-scale post-marketing safety surveillance, but conventional disproportionality methods produce thousands of drug-event associations requiring further investigation. We present a scalable framework that combines deterministic signal detection, multidimensional evidence profiling, and agentic investigation with external scientific evidence. We processed approximately 20.7 million FAERS reports using a Parquet-DuckDB architecture. Stage 1 detects candidate associations using the reporting odds ratio (ROR), proportional reporting ratio (PRR), and empirical Bayes geometric mean (EBGM). Stage 2 evaluates six dimensions: temporal reporting, therapeutic-class consistency, disease context, comedications, patient severity, and FDA labeling. Stage 3 uses two coordinated large language model agents to integrate these findings and assess evidence from PubMed and ClinicalTrials.gov, with deterministic validation and targeted self-correction. Across myeloma, leukemia, and lymphoma, the framework investigated 5,223 candidate signals; 5,220 (99.9%) completed investigation and passed automated validation. External evidence supported 41.3-43.5% of core drug-event associations, and 42.4-46.2% of signals had at least one supported contextual component. External support was negligibly correlated with disproportionality strength. Cross-model comparison showed greater consistency in core association assessments than in individual evidence components. These results demonstrate the feasibility of scalable, reproducible, evidence-grounded agentic investigation that complements statistical signal detection. Code: https://github.com/hosseinsholehrasa/FAERS-Agentic-Investigation",
      "published": "2026-12-24T17:42:26Z",
      "abstract_url": "http://arxiv.org/abs/2612.41316v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41316v1",
      "categories": [
        "q-bio.QM",
        "cs.AI"
      ]
    },
    {
      "title": "Leveraging Generative Uncertainty Modeling for Distributionally Robust Offline Reinforcement Learning",
      "authors": [
        "Jiaqi Wen",
        "Xi Chen",
        "Laixi Shi",
        "Jianyi Yang"
      ],
      "abstract": "Distributionally robust offline RL addresses the challenge of distribution shift of deployment environment by optimizing policies against an uncertainty set of environment dynamics. The uncertainty-set design is critical: it should capture diverse distribution shifts for robustness while excluding unrealistic shifts that lead to overly pessimistic policies. Existing methods often assume rectangular uncertainty, which can combine locally worst-case transitions that cannot coexist in a single environment. Many also rely on standard distribution discrepancy measures:Φ-divergences ignore support-space geometry, while Wasserstein sets can be computationally challenging in high-dimensional continuous settings. To capture non-rectangular, diverse yet plausible shifts, we construct a generative uncertainty set using flow models which can generate diverse and plausible trajectories. The proposed set captures temporally coupled dynamics shifts through shared model parameters while maintaining consistency with offline data via a tractable flow-matching constraint that implies a Wasserstein bound. Building on this uncertainty model, we develop Generative Uncertainty-Augmented Robust Offline RL (GURO-RL), which addresses value evaluation and adversarial optimization under flow-based uncertainty and finite offline data. Experiments across multiple applications demonstrate that GURO-RL improves policy robustness under diverse distribution shifts.",
      "published": "2026-12-24T17:31:40Z",
      "abstract_url": "http://arxiv.org/abs/2612.41298v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41298v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Audit Starvation: When Budget-Constrained Oversight of LLM Agents Neglects Violation Types, and What Fixes It",
      "authors": [
        "Aymen Fakhreddine"
      ],
      "abstract": "We investigate how budget-constrained oversight of agents built on large language models (LLMs) distributes human audits across kinds of instruction violations. Such oversight rests on imperfect monitors and a small audit budget, usually spent on the actions the monitors score as most suspicious. Ranking by the true likelihood ratio of the monitor scores maximizes overall violation recall at a fixed budget under the assumed deployment distribution, but overall recall averages over violation types. Using three agentic environments, two worker models, and 10,800 labeled decisions, we observe: two cheap monitors (semantic entropy and an LLM judge) have complementary blind spots; auditing by a fitted approximation of the likelihood-ratio ranking catches the type the judge misses less often than random auditing would, at every budget we test; and aggregate metrics do not reveal this. A judge ablation shows that one blind spot comes largely from missing information: revealed the principal's true requirement, the judge ranks those violations about as well as the others. Repairing it, however, can move the starvation to the type the remaining monitor misses, and for a worker whose violations are dominated by one type, score-ranked auditing misses whole types even with the informed monitor (an observational finding). We evaluate remedies as a multi-objective problem, trading overall recall against worst-type recall. In pooled evaluation with full calibration labels, a robust linear program over monitor-score strata recovers the starved type in all environments, but its advantage over the best mixture of ranking and random audits is significant only in configurations with severe starvation; selection rules do not improve on a fixed policy. Analyses of the expanded errands dataset followed a plan frozen before three new seeds were collected, including a prospective evaluation on those seeds.",
      "published": "2026-12-24T17:13:00Z",
      "abstract_url": "http://arxiv.org/abs/2612.41276v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41276v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model",
      "authors": [
        "Yuqi Chen",
        "Sixuan Li",
        "Qinglin He",
        "Xueai Li",
        "Henry Hengyuan Zhao",
        "Arden Sun",
        "Sijie Hu",
        "Zhan Lin",
        "Yunfeng Cai",
        "Bin Zhu",
        "Zhiwu Chen",
        "Ying Li"
      ],
      "abstract": "Must a large language model (LLM) reason about every individual to simulate a society accurately? We find that learning to predict individual actions can improve collective forecasts, yet accurate social simulation does not require reasoning about every individual. We introduce SocietyFold, which preserves individual interactions while adapting the scale of prediction. We train a unified social world model using Cross-Scale Social Reasoning (CSSR), a bottom-up approach that aggregates individual actions into group and population counts. During top-down inference, collective forecasts guide selective reasoning about who acts. We build TRACE-TREE from public social media records, linking 10,000 information cascades to a network of 22.1 million accounts. Joint fine-tuning outperforms single-scale training at all three scales. Under individual inference, our trained model, SocietyFold-4B, reduces mean absolute error (MAE) in next-generation share counts by 29.4% relative to the best zero-shot result among nine general-purpose LLMs. Across all 11 topics and five language groups, SocietyFold achieves lower prediction error than two efficient simulation baselines using the same model. By switching from individual to adaptive inference, we reduce MAE in final cascade size by 61% and token consumption by 93.4%.",
      "published": "2026-12-24T17:04:17Z",
      "abstract_url": "http://arxiv.org/abs/2612.41259v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41259v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.SI"
      ]
    },
    {
      "title": "DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization",
      "authors": [
        "Zhexuan Gu",
        "Zonglin Yang",
        "Guan Wang",
        "Yancheng Yuan"
      ],
      "abstract": "Post-training quantization (PTQ) substantially reduces the deployment costs of large language models (LLMs), yet preserving model quality remains challenging at extremely low bit widths. In this paper, we propose DuetQ, an efficient optimization framework that jointly optimizes the codebooks and assignments for PTQ. The key idea is to decouple continuous layer-wise reconstruction loss from discrete quantization by an equivalent reformulation. Importantly, the resulting quantization subproblems admit exact solutions for both affine quantizers and nonuniform scalar codebooks. We establish the convergence of the DuetQ method for PTQ. Moreover, we establish an asymptotic R-linear rate of the sequence generated by DuetQ, which justifies its efficiency for PTQ from the theoretical perspective. Extensive experiments across three LLMs with model parameters from 1B to 14B demonstrate that DuetQ consistently outperforms competing PTQ baselines in both perplexity and average zero-shot task accuracy. We also extend DuetQ to diffusion transformers, achieving superior fidelity to full-precision image generations under 4-bit weight quantization. We release quantized checkpoints for Mistral-7B and PixArt-$Σ$ at https://huggingface.co/Pi-y.",
      "published": "2026-12-24T16:45:16Z",
      "abstract_url": "http://arxiv.org/abs/2612.41241v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41241v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "MIF-Diag: LLM-based metric-log fusion for metrics-insufficient fault diagnosis in big-data platforms",
      "authors": [
        "Xuewei Chen",
        "Gou Tan",
        "Pengfei Chen"
      ],
      "abstract": "Fault diagnosis is important for timely recovery in big-data platforms. Existing multimodal methods combine metrics and logs for fault diagnosis. However, metrics collected within a monitoring window can provide limited information for distinguishing fault types. Existing studies mainly examine the effect of removing metrics and provide limited evidence about fault diagnosis under this condition. We define such cases as metrics-insufficient faults (MIFs) and construct HadoopMIF to evaluate fault diagnosis under this condition. HadoopMIF pairs metrics and logs from the same monitoring window and records collection groups for evaluation. We propose MIF-Diag to combine diagnostic information from logs with complementary information from metrics. We extract features from both sources and use feature tokenization to convert them into a fixed-length sequence of embeddings for a pretrained large language model. We train DoRA adapters for fault detection and transfer the learned parameters to initialize fault classification. In group cross-validation on HadoopMIF, metrics alone yield a mean Cause Macro-F1 of 41.89%. Joint inputs achieve 89.72%, an improvement of 11.49 percentage points over logs alone. With fault detection decisions fixed, adapter transfer improves Cause Macro-F1 by 1.30 percentage points over direct fault classification training. After separate training on public Spark data, the fault detection model achieves 87.77% mean binary Macro-F1.",
      "published": "2026-12-24T16:31:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.41219v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41219v1",
      "categories": [
        "cs.SE",
        "cs.AI"
      ]
    },
    {
      "title": "Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints",
      "authors": [
        "Udvas Das",
        "Achraf Azize",
        "Debabrota Basu"
      ],
      "abstract": "In sequential decision-making tasks, such as adaptive clinical trials, we aim to identify a reward-maximising policy over possible decisions while abiding by safety and resource constraints, which might not be known a priori. We study these problems in terms of identifying a safe and optimal policy with a fixed confidence level in the multi-armed bandit setting, where pulling each arm yields correlated, noisy reward and cost signals. First, we characterise the statistical instability of exactly identifying the safely optimal policy. Then, we derive information-theoretic lower bounds for identifying a safe and $ε$-optimal policy for unstructured and linear bandits with multiple linear constraints. These results significantly extend the existing lower bound on identifying the unique best arm under a single constraint. Next, we design a lower-bound-driven algorithmic framework, PRUNE, that plugs in the sequentially estimated reward and cost means in the lower bound, and solves it for sampling and stopping with safely optimal recommendations. Finally, we prove that PRUNE is $δ$-correct and, for unstructured Gaussian bandits with unknown linear constraints, asymptotically optimal up to the discretisation of its answer set: its expected stopping time matches the lower bound of a grid of answers of mesh $η$, which converges to the lower bound as $η\\to 0$, without assuming a unique easiest answer.",
      "published": "2026-12-24T16:16:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.41198v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41198v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "stat.ME",
        "stat.ML"
      ]
    },
    {
      "title": "Exploring Argumentative Knowledge in LLMs through Large-Scale Materialization",
      "authors": [
        "Martin Diller",
        "Sarah Alice Gaggl",
        "Yujia Hu",
        "Abdul Rehman Huzaifa",
        "Simon Razniewski",
        "Doreen Straß"
      ],
      "abstract": "Large language models (LLMs) owe much of their success to internalized knowledge whose nature and scope remain poorly understood. This holds in particular for substantive argumentative knowledge - knowledge of arguments and counterarguments on controversial topics. Understanding the extent and quality of this knowledge is of particular interest as LLMs are increasingly used for argumentative tasks and for generating arguments in downstream applications, and as argumentation has also been proposed as a reasoning scaffold for improving the accuracy, transparency, and diversity of LLM outputs. Building on recent work on large-scale materialization of factual knowledge from LLMs, we present and evaluate a pipeline for recursively materializing argumentative knowledge in the form of abstract argumentation graphs, where nodes represent clusters of arguments judged to be rephrasings of one another and edges represent attacks. The materialization process is initiated by a controversial question. Through the recursive elicitation of counterarguments, we aim to explore the broader argumentative space induced by that question, including arguments concerning subsidiary issues. Applied to four questions using Llama-3.3-70B-Instruct, the pipeline yielded approximately 47,300 to 57,700 argument clusters and 100,000 to 108,900 directed attack relations per question. We investigate the growth, structure, and content of the resulting graphs. A preliminary human evaluation for one of the questions, concerning vegetarianism, suggests that the elicited arguments are generally well formed, while also highlighting challenges in identifying rephrasings and preserving attack relations during consolidation.",
      "published": "2026-12-24T15:51:57Z",
      "abstract_url": "http://arxiv.org/abs/2612.41160v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41160v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Spatial World Model: Spatially Structured Latent Dynamics and Planning",
      "authors": [
        "Chi-Yao Huang",
        "Xiangrui Liu",
        "Sangmin Jung",
        "Aayush Atul Verma",
        "Shlok Mohanty",
        "Duo Lu",
        "Yezhou Yang"
      ],
      "abstract": "Latent world models have emerged as a compelling approach to learning environment dynamics through reward-free representation learning. However, their latent dynamics often remain entangled and geometrically unstructured, limiting their interpretability and utility for downstream planning. In this paper, we introduce Spatial World Model (SWM), a framework for learning spatially structured latent dynamics. SWM structures the latent space through two complementary geometric properties: orthogonality and directional ordering. Orthogonality enforces mutually orthogonal latent directions, while directional ordering arranges each latent-transition projection according to its corresponding state-transition component. These properties yield a spatially structured latent space that reflects the spatial organization of the environment. Building on this structure, we construct a goal-directed latent heuristic by projecting the current-to-goal latent displacement onto the learned directions. We incorporate this heuristic into Spatial-Aware Latent Planning (SLP), which guides search over a latent roadmap and composes local world-model predictions into long-horizon plans. Experiments on OGBench PointMaze validate the spatial structure learned by SWM and show that SLP outperforms comparison methods at larger goal offsets and longer execution horizons.",
      "published": "2026-12-24T15:47:29Z",
      "abstract_url": "http://arxiv.org/abs/2612.41156v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41156v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models",
      "authors": [
        "Mengqi Li",
        "Xiao Li"
      ],
      "abstract": "A looped Transformer reuses its layers across $R$ passes per token, writing new keys and values (KV) each pass. As each pass reads earlier KV and forwards its hidden state, even a discarded pass reshapes later writes, coupling how well a policy reads a cache with the cache it builds. Separating roles on frozen Ouro and ARLoop shows strong readers can be poor writers: on Ouro-1.4B (1,280 MMLU-Pro items), half-KV policy 1133 leads 1222 by 4.4 points on Ouro's cache yet trails by 8.0 when each builds its own; on ARLoop, pairing one policy's writes with another's reads beats both, and changes propagate through unread passes into generation and dialogue. Tracing read dependencies gives exact prefill critical paths (linear in prompt length with lookahead), copying bounds, and $2R-3$ prefix classes for $2^R-R-1$ two-slot policies. In vLLM, class-keyed prefixes prevent silent corruption and halve 8K serving time on 8-token replies ($1.04\\times$ at 256), while read-only terminal reuse (RTR-RO) shares one trained-depth prefix across depths ($2.97\\times$ faster prefill; 72 to 24 GiB at 12 passes) and shows when extra passes beat native depth. The code is available at https://github.com/ElementQi/looped-kv.",
      "published": "2026-12-24T15:39:52Z",
      "abstract_url": "http://arxiv.org/abs/2612.41143v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41143v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Deslopper",
      "authors": [
        "Siva Rajesh Kasa",
        "Santhosh Kumar Kasa",
        "Owais Makroo"
      ],
      "abstract": "It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \\textit{\\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in code reviews can appear out of place in a pure mathematics paper. Detecting and quantifying slop therefore requires an explicit reference corpus for the relevant domain and task to serve as a baseline.",
      "published": "2026-12-24T15:38:20Z",
      "abstract_url": "http://arxiv.org/abs/2612.41139v1",
      "pdf_url": "https://arxiv.org/pdf/2612.41139v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    }
  ]
};
