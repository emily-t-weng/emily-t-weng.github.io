const PAPERS_DATA = {
  "last_updated": "2026-12-09 10:54:56 UTC",
  "query": "cat:cs.AI AND (all:\"large language model\" OR all:\"machine learning\")",
  "papers": [
    {
      "title": "Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue",
      "authors": [
        "Laurentiu-Georgian Vasilescu",
        "Ritvik Gupta",
        "Pavlos Andreadis"
      ],
      "abstract": "AI systems increasingly act as social actors in people's decisions: they persuade, negotiate, and take actions on a person's behalf. Measuring how such a system bears on a decision is a precondition for studying whether it supports a person's agency or exploits them. Large language model (LLM) judges can score the behavior, but agreement with human raters, their standard validation, shows that the judge scores as a rater would, not that what it scores corresponds to the actual outcome. We ask what recorded outcomes alone can establish about such a judge, using one simple test: given a theory-grounded rubric, do an LLM judge's reply-level and trajectory-level scores predict the final decision, at each stage of the interaction? In negotiation, under a strong reasoning judge, our rubric's scores cut held-out prediction error by 39.3% in the final quartile of the interaction. A generic natural-language-generation quality rubric, scored by the same judge, cuts it by 4.3%, and adds nothing beyond explicitly stated agreements and refusals, where ours still does. The behaviors our rubric scores predict success early in the interaction and failure late, an effect that whole-conversation scoring averages away. Human raters applying the same rubric agree with a lower-cost judge as closely as they agree with each other, and their scores predict the decisions comparably. With only the rubric swapped, the instrument transfers to persuasion for charitable donation, where the outcome is a human's decision to donate, cutting prediction error by 27.0% in the final quartile while the generic rubric under that same judge does no better than the base rate. The instrument gives developers behavior-level feedback and researchers a measure of how an agent's behavior relates to the decisions people make.",
      "published": "2026-12-08T18:53:15Z",
      "abstract_url": "http://arxiv.org/abs/2612.13673v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13673v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Controlling Robot Behavior at Inference Time: Weights-based SAE Steering in Vision Language Action Models",
      "authors": [
        "Sweta Jena",
        "Shruthi Muthukumar",
        "Adithya Casichetty Addepalli",
        "Likhit Bhogadi",
        "Ronit Jalihal",
        "Hemang Jain",
        "Ponnurangam Kumaraguru"
      ],
      "abstract": "Vision Language Action (VLA) models map multimodal inputs to robot actions, yet their interpretability remains critically underexplored (unlike in LLMs and VLMs) despite the direct physical consequences of failures. Furthermore, the scarcity of robotics data constrains conventional interpretability methods. We address both challenges via inference-time steering. We apply a Sparse Autoencoder (SAE) based steering method that operates directly on weight vectors rather than activations, disentangling polysemantic features to precisely amplify target concepts without additional training data. Using OpenVLA-Libero10 on long-horizon tasks, we first benchmark prompt based and prior weight space steering baselines. Our proposed SAE based steering reduces execution time by 0.5-1.42 seconds and improves task success at certain steering strengths on LIBERO-10 for the concept \"fast\". Our work establishes the effectiveness of SAE-based weight-space steering framework for VLA models and surfaces fundamental asymmetries in concept controllability, offering key insights for safe, interpretable robot deployment. Code: https://github.com/sweta-98/RSAI_VLA_interp",
      "published": "2026-12-08T18:28:55Z",
      "abstract_url": "http://arxiv.org/abs/2612.13645v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13645v1",
      "categories": [
        "cs.AI",
        "cs.LG",
        "cs.RO"
      ]
    },
    {
      "title": "Noise Schedule Tuning for Flow Matching",
      "authors": [
        "Maria-Florina Balcan",
        "Nicholas M. Boffi",
        "Andreas Kalavas",
        "Weina Wang"
      ],
      "abstract": "Flow matching is a major framework for generative modeling in AI, where the goal is to generate new data samples from the same distribution as training data. At a high level, flow matching generates data by transforming a Gaussian distribution into the data distribution through an ordinary differential equation (ODE). A key design choice is the noise schedule, which specifies the path of this transformation, and has a significant effect on performance. While there has been a growing body of work recently on how the noise schedule affects the error incurred by the numerical solver of the ODE, much less is understood about its interaction with training. In this paper, we study an emerging training approach for flow matching that we call train and tune. Under this approach, one first trains a model without committing to a particular noise schedule, and then uses separate tuning data to select a schedule on which the trained model performs well. We propose the first theoretical formulation of this tuning procedure as a statistical learning problem, which allows us to isolate the statistical complexity of noise schedule tuning from other sources of complexity in the flow matching pipeline. We focus on the following fundamental question: how much tuning data is needed to learn a near-optimal noise schedule? Our main result gives an upper bound on this sample complexity, establishing a first statistical foundation for noise schedule tuning. Our analysis brings together tools from reproducing kernel Hilbert space analysis, algebraic geometry, and statistical learning theory.",
      "published": "2026-12-08T18:23:03Z",
      "abstract_url": "http://arxiv.org/abs/2612.13634v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13634v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Safe Deployment-Time Learning from Untrusted Users",
      "authors": [
        "Derda Kaymak",
        "Bing Liu"
      ],
      "abstract": "An agent learning after deployment must get labels for novel classes from users. A practical pipeline, which we call DTL, checks each label against a vision-language model (VLM) and the agent's classifier, and asks a large language model (LLM) whether a new word is a synonym of a known one. These checks open two attack channels. An adversary who names a new class first and steers the LLM gets it absorbed by an existing one without a wrong label, misnaming up to 89.1% of its test images. One that shows only images the VLM accepts under a wrong name gets almost all false labels learned. We propose SafeDTL, where the agent's visual evidence decides: the learner consents before a label joins a known class, an LLM synonym verdict stays a proposal until images under both names look alike, and repeatedly refuted claims are removed. Given the best of several attacker strings in full, a real LLM (GPT-5.6 Terra) proves as steerable as our worst case, and prompt hardening leaves the channel open. Across four benchmarks, SafeDTL holds the first attack to at most 2.2% and camouflaged false labels to at most 26.2% (DTL: 95.0-100.0%), changing clean accuracy by -1.1 to +2.0 points.",
      "published": "2026-12-08T18:23:03Z",
      "abstract_url": "http://arxiv.org/abs/2612.13633v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13633v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models",
      "authors": [
        "Sike Xiang",
        "Yuqicheng Zhu",
        "Bohang Sun",
        "Amir Atapour-Abarghouei",
        "Jialin Yu"
      ],
      "abstract": "Diffusion large language models (dLLMs) generate answers through iterative denoising, where an incorrect answer along one trajectory does not necessarily preclude a correct answer along another. A phrase-level reachability analysis on Dream shows that the reference answer remains latently reachable for 15.04\\% of default errors on SimpleQA at a candidate depth of 20. However, we observe a temporal asymmetry: factual errors are easier to detect late in denoising, when corrective interventions have already become less effective. Motivated by these findings, we formulate hallucination mitigation as a selective trajectory search problem and introduce ReTrace, a framework that uses late-stage evidence from previous trajectories to guide early interventions in subsequent runs. ReTrace reassesses alternative trajectories without access to gold answers and uses Learn Then Test (LTT) to select search policies under constraints on detection misses among recoverable errors and harm to originally correct answers. On SimpleQA with Dream, ReTrace corrects 60 default errors while damaging only two correct responses, raising accuracy from 2.66\\% to 9.35\\%. Experiments across multiple dLLM backbones and factual question answering benchmarks demonstrate the potential of trajectory search for hallucination mitigation without updating backbone parameters or accessing external knowledge at inference time.",
      "published": "2026-12-08T17:48:11Z",
      "abstract_url": "http://arxiv.org/abs/2612.13589v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13589v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Reference-Free Skill-Based Self-Evolution for Professional Work",
      "authors": [
        "Ziru Chen",
        "Ramya Sree Boppana",
        "Linfeng Song",
        "Mehran Khodabandeh",
        "Nanyun Peng",
        "Huan Sun",
        "Florian Luisier",
        "Honglong Cai"
      ],
      "abstract": "Skill-based self-evolution offers a promising way for agents to learn from their experience, but existing methods largely rely on external verifiers to identify successful and failed trajectories. This assumption breaks down for many real-world professional tasks, where success is qualitative, implicit, and difficult to verify. In this paper, we study whether skill evolution can succeed in this non-verifiable setting. We adapt SkillOpt into SkillOpt-GDP, a fully reference-free pipeline that uses LLMs to critique trajectories, generate skills, and validate proposed updates without ground-truth verifiers or rubrics. On GDPval, SkillOpt-GDP improves weighted rubric scores by up to 5.0 absolute points, with learned skills transferring to unseen JobBench tasks for gains of up to 4.3 points. To understand when skill evolution succeeds, we introduce GDPJudgeBench, a diagnostic benchmark for trajectory critique and validation. Our analysis shows that critique quality determines the usefulness of candidate skill updates, and validation determines whether the updates are retained correctly. In short, our results establish the feasibility of reference-free skill evolution while identifying LLM self-verification as a key bottleneck for scalable agent self-evolution.",
      "published": "2026-12-08T17:45:43Z",
      "abstract_url": "http://arxiv.org/abs/2612.13587v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13587v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.LG"
      ]
    },
    {
      "title": "Training Language Models to Orchestrate Their Own Exploration",
      "authors": [
        "Ian Wu",
        "Yuxiao Qu",
        "Amrith Setlur",
        "Shilun Li",
        "Xuandi Ren",
        "Satyaki Chakraborty",
        "Venkatesan Guruswami",
        "Aviral Kumar"
      ],
      "abstract": "LLMs have become increasingly capable of solving difficult problems, with much of this progress driven by scaling test-time compute through chain-of-thought (CoT) reasoning. However, we find that as generated CoT grows longer, an increasing fraction of computation is spent developing and refining approaches already pursued earlier in the same CoT, rather than exploring new directions. We call this phenomenon exploration contraction. Multi-agent orchestration offers a promising way to sustain further exploration: an orchestrator explicitly reasons about which directions to explore, while separate agents execute these directions in parallel. However, we find that existing LLMs struggle to orchestrate exploration effectively. They often spend substantial compute solving problems themselves, propose redundant directions, and terminate exploration prematurely, and these pathologies do not reduce as we scale model size. Consequently, multi-agent orchestration with existing LLMs yields only minor improvements over simple CoTs. To address this, we introduce LOrE (Learning to Orchestrate Exploration), a two-stage procedure for training an orchestrator LLM to coordinate multi-agent exploration. We first midtrain the model on synthetic rollouts designed to instill effective orchestration behaviors. We then optimize the orchestrator via multi-turn RL, combining downstream task rewards with an exploration bonus. Our 9B and 27B orchestrators trained with LOrE sustain broader exploration and continue improving performance as test-time compute scales beyond 1M tokens on research-level benchmarks in computer science, mathematics, and the natural sciences.",
      "published": "2026-12-08T17:24:48Z",
      "abstract_url": "http://arxiv.org/abs/2612.13552v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13552v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Recovery, Transfer and Forgetting with On-Policy Distillation",
      "authors": [
        "Ashutosh Adhikari",
        "Florian Strub",
        "Tom Hosking"
      ],
      "abstract": "On-policy distillation (OPD) is a crucial part of modern language model post-training, allowing practitioners to combine multiple experts into a single model and to train performant small models by distilling from larger teachers. Yet little is known about what a student actually inherits from its teacher with OPD: how much of the teacher's expertise it acquires, how its skills change in domains it is not distilled on, and how both depend on the teacher. We present a rigorous study of OPD in a realistic experimental setting, that tests \\emph{recovery} of the teacher's expertise in the distilled domain, \\emph{transfer} of the teacher's expertise in domains the student never sees, and \\emph{forgetting} of skills that neither the teacher nor the distillation data covers. Across two model families, three domains, RL and SFT teachers, and single and multi-teacher setups we find that students \\emph{recover} over 95\\% of the teacher's expertise; without seeing a single prompt from it, significantly but partially \\emph{transfer} their teachers' expertise in other domains; and show no systematic \\emph{forgetting}. We find \\emph{recovery} is reached early and is maintained as training continues, \\emph{transfer} grows with additional steps, and longer training does not cause \\emph{forgetting}. We confirm that our findings hold for multi-teacher distillation, distillation from SFT teachers, and distilling across model sizes. We conclude that OPD is a sample-efficient and robust method, and practitioners can safely scale OPD without trading away students' other capabilities.",
      "published": "2026-12-08T17:20:56Z",
      "abstract_url": "http://arxiv.org/abs/2612.13544v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13544v1",
      "categories": [
        "cs.LG",
        "cs.AI"
      ]
    },
    {
      "title": "The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse",
      "authors": [
        "Zhicheng Zheng",
        "Cheng Zhang",
        "Shengping Yu",
        "Tianxiang Zhao"
      ],
      "abstract": "Block diffusion language models enable KV caching and variable-length generation by replacing full-sequence bidirectional attention with fixed-size blocks that are bidirectional internally but autoregressive across them. We show that this cross-block autoregression brings the reversal curse back when a fact spans two blocks, which we call the block boundary curse. After fine-tuning three block diffusion models, reverse accuracy on the same facts drops from 68-82% within a block to at most 0.8% across blocks. Under block-causal training, no loss predicts an earlier block from later text. Reordering fixes add this loss, but models complete partly masked targets from visible fragments. By contrast, mask-based fixes let earlier blocks attend forward, but in two-stream training with clean and noisy copies, later clean blocks already read the entity and echo it back. We propose FoldBlock, a fine-tuning method that mixes unchanged documents with single-stream reverse views. Each reverse view has no clean copy and folds a subsampled, shuffled set of later sentences before a heavily masked target block. Inference adds no parameters and keeps the native block-causal mask, decoder, and prefix KV cache. On six benchmarks, FoldBlock raises overall reverse recall from 0.8-5.3% to 55.7-63.1%, beating all native-mask baselines while keeping forward recall.",
      "published": "2026-12-08T17:12:32Z",
      "abstract_url": "http://arxiv.org/abs/2612.13531v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13531v1",
      "categories": [
        "cs.CL",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "OfficeRL: Training Office-Editing Agents via Verified Task Synthesis",
      "authors": [
        "Mingxuan Li",
        "Jingbo Zhou",
        "Le Zhang",
        "Dejing Dou",
        "Hua Wu"
      ],
      "abstract": "Large language model (LLM) agents show promise for improving productivity in knowledge work, where editing documents, spreadsheets, and presentations is a routine activity. Prior work has focused largely on application-specific tasks such as generating slides and performing spreadsheet calculations. How to systematically train agents through reinforcement learning (RL) to make precise, user-specified edit actions across applications remains underexplored. A central challenge is to translate the intended effects of diverse Office operations into conditions that can be verified reliably in the saved file. We present OfficeRL, to our knowledge the first open RL environment for training Office-editing agents with verifiable rewards across Word, Excel, and PowerPoint. We unify editing tasks across the three applications by encoding the expected effects of Office operations as 675 executable rules over Office Open XML (OOXML) files. Then we use a synthesis pipeline that combines rules to create multi-goal editing tasks for documents retrieved from Common Crawl or generated by LLMs. A deterministic scorer applies the relevant rules and whole-file integrity checks to each submitted document. We train Qwen3.5-9B on these tasks in OfficeRL using group-relative RL (DPPO-TV). The resulting model, OfficeRL-9B, outperforms its base model on four external professional benchmarks (SpreadsheetBench Verified, PPT-Eval, WordEval, and OmegaUse-OfficeVal) and surpasses the larger Qwen3.5-35B-A3B on each benchmark's primary metric. Relative to Qwen3.5-9B, it improves the success rate on PPT-Eval by 20.0 percentage points and the pass rate on SpreadsheetBench Verified by 18.8 points. We openly release all assets at https://github.com/baidu-frontier-research/OfficeRL.",
      "published": "2026-12-08T16:15:42Z",
      "abstract_url": "http://arxiv.org/abs/2612.13448v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13448v1",
      "categories": [
        "cs.AI",
        "cs.CL",
        "cs.HC"
      ]
    },
    {
      "title": "What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA",
      "authors": [
        "Haoxuan Zhu",
        "Guofeng He",
        "Ruolin Peng",
        "Ziyue Tang",
        "Xuan Zhang",
        "Yi Chang",
        "Zhenkun Zhou"
      ],
      "abstract": "Voting, multi-agent discussion, and cheap-first cascades trade API cost for accuracy in large language model (LLM) applications. Prior comparisons count calls or tokens, or price errors only for model and cascade choice, yet a deployment pays both for API calls and for fixing remaining errors. We price both in US dollars on financial numerical question answering. Five LLMs answer 1,047 FinQA and 695 TAT-QA questions with single calls, three-sample voting, and two-round discussion, and we test agreement-gated cascades frozen on FinQA dev. Extra calls mainly help break ties: tie-fallback voting stays within about 1.0 point of its first draw, and discussion fixes wrong majorities on at most 1.6% of questions. Among questions with at least two valid wrong draws, 63.5-100% yield a majority for the same wrong answer. On FinQA, all three prespecified cascades capped at 30% of baseline cost fail the non-inferiority test with a 3-point margin under the primary and post-hoc scorers. Two pass a sensitivity check based on FinQA's execution metric. At $0.56 per error, one percentage point of accuracy is worth about five times the API savings of each cascade. For GLM plurality and discussion, FinQA break-even gains (0.14-0.65 points) are smaller than the estimated minimum detectable effects across both datasets (2.1-2.8 points).",
      "published": "2026-12-08T15:50:18Z",
      "abstract_url": "http://arxiv.org/abs/2612.13402v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13402v1",
      "categories": [
        "cs.CL",
        "cs.AI"
      ]
    },
    {
      "title": "Homework in the Wild: Revealing the Perception-Reasoning Imbalance in Multimodal Foundation Models",
      "authors": [
        "Fan Gao",
        "Yahui Liu",
        "Zhaoxing Zhang",
        "Jiyang Qi",
        "Jiahui Yang",
        "Dongjia Zhao",
        "Chunsheng Shi",
        "Chao Yuan",
        "Cheng Chen",
        "Mu Chuan"
      ],
      "abstract": "Recent multimodal large language models (MLLMs) can solve Olympiad-level reasoning problems from clean images yet struggle to read basic symbols and spatial relations in human-legible photographs. We term this mismatch between advanced reasoning and fragile visual perception the Perception-Reasoning Imbalance. To investigate this imbalance, we introduce Homework in the Wild (HIW-100), a benchmark comprising 100 homework problem groups that pair naturally captured student photographs with corresponding digital versions. Across 15 frontier MLLMs, accuracy drops by 21.0-60.0 percentage points on photographs, with a mean drop of 33.9 points. Extended reasoning, using token budgets up to 96K or provider-specific maximum reasoning settings, does not close this gap: the best observed wild-image accuracy is 69.0%, and some models regress by up to 13.0 points. Error analysis identifies perceptual errors in 87.8% of 288 audited clean-correct/wild-incorrect responses, involving glyph recognition, spatial relation binding, and separation of printed content from student annotations. Attention analysis, together with image rotation correction and handwriting removal, provides further evidence for these perceptual failures. Motivated by these findings, we develop a self-alignment method that trains a model on its own verified clean-image solutions paired with synthetically degraded views. This approach improves wild accuracy by 7.0-9.0 points and reduces the clean-wild gap by 23.7%-31.6%, alongside a 2-3-point decline in clean-image accuracy. Together, our benchmark, diagnostic analyses, and self-alignment method provide a systematic approach to identifying and reducing perceptual failures in real-world multimodal reasoning.",
      "published": "2026-12-08T15:45:10Z",
      "abstract_url": "http://arxiv.org/abs/2612.13392v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13392v1",
      "categories": [
        "cs.CV",
        "cs.AI"
      ]
    },
    {
      "title": "Availability-Adaptive Scheduling for Collaborative Edge Domain Adaptation under Intermittent Participation",
      "authors": [
        "Stefan Behfar"
      ],
      "abstract": "Language models at the edge must learn new knowledge, such as a bank's internal code, that appears in some branches at different times. We study three problems that block this learning. (1) Knowledge exists only in local records: public-prior methods such as CrossLM transfer public knowledge and cannot learn an arbitrary new code; (2) a client contributes only if it is online, holds current records and is selected, and in our trace only about a third of online clients hold records from the current round; (3) a code is held by many clients over its lifetime, but the holders are often offline or without records when the code is needed, so redundancy does not guarantee timely exposure. We propose Availability-Adaptive Scheduling (AAS), which ranks online clients by availability, persona, recency and semantic utility. On a financial workload in which new internal codes are introduced at intervals, we find that: (1) a shared model learns the codes, while a public-prior model does not: with 100 clients, an all-client oracle raises code accuracy from 5% (chance) to 77.5-95%, although three of 20 codes are never learned; with 35 clients, all trained policies reach 90-100% against 20% (chance) for a CrossLM-style public-prior student; (2) with 0, 30 or 60% of 100 clients offline, AAS is ahead of other baselines in code accuracy; and it detects more pairs compared to baselines: Random, Top availability, Oort, FedGS, F3AST, REFL; (3) scheduling costs a median 2.31% of training time at 35 clients and 3.51% at 100 clients, which is small for our pool size.",
      "published": "2026-12-08T14:32:17Z",
      "abstract_url": "http://arxiv.org/abs/2612.13278v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13278v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory",
      "authors": [
        "Zhecheng Hu",
        "Yuanyi Xu",
        "Siyu Li",
        "Zhixu Li",
        "Wei Wang"
      ],
      "abstract": "Modern linear sequence models store and overwrite key-value associations in a fixed-size matrix memory via delta-rule writes. Tying erasure to writing through one coupled gate creates a retention barrier: repeatedly editing one set of facts erases untouched facts, even when every edit is reverted so the final dictionary matches the initial one. Although a matrix memory has area equal to its key times value dimension, we prove that coupled delta updates with arbitrary unit keys cap reliably retrievable writes at linear in the key dimension alone. This deterministic barrier holds across insertion and revision passes, even with per-channel forgetting or separate erasure. As an idealized reference, Exact-Diff cancels revision history at stable keys given external old values; under random keys and values, its achievable load scales with the matrix area. On correlated dialogue streams, passing old values only to decoupled GDN-2 gates offers little benefit in our scaffold, whereas opening its write vector learns approximate subtraction yet still trails Exact-Diff under repeated edits. Controlled sweeps, causal surgery on a frozen language model, and a fixed-budget Wikipedia replay confirm why the write interface governs revision capacity and where dense matrix memory yields to explicit archives.",
      "published": "2026-12-08T14:29:05Z",
      "abstract_url": "http://arxiv.org/abs/2612.13272v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13272v1",
      "categories": [
        "cs.LG",
        "cs.AI",
        "cs.CL"
      ]
    },
    {
      "title": "Quantum number based machine learning of observables",
      "authors": [
        "Thomas Schnake",
        "Alastair J. A. Price",
        "O. Anatole von Lilienfeld"
      ],
      "abstract": "Quantum numbers specify the various solutions to Schrödinger's equation. Yet their use in common machine learning (ML) electronic ground-state models has remained elusive despite molecular and materials properties exhibiting kinks or discontinuities whenever diabatic quantum states cross spontaneously. We introduce symmetry-based quantum numbers (SQN) in order to identify diabatic states which render the prediction of quantum properties learnable by virtue of guaranteed smoothness. Molecular energies and forces along relevant distortion vectors can be tracked more effectively with SQNs than with more conventional complex, costly, and sometimes ill-defined wavefunction overlap tracking. Inclusion of SQN in expert mixture ML models reduces prediction errors by several orders of magnitude across various downstream learning tasks. We demonstrate the applicability of this approach for excited states of a particle in a box, for molecular orbital energies and forces in benzene and its BN-doped derivatives, and for ground and excited states along the [2+2] condensation reaction path of cis-2-butene.",
      "published": "2026-12-08T14:28:42Z",
      "abstract_url": "http://arxiv.org/abs/2612.13271v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13271v1",
      "categories": [
        "physics.chem-ph",
        "cs.AI"
      ]
    },
    {
      "title": "MSAF-NeXt: A Unified Multi-Scale Feature Fusion Framework for Facial Emotion Recognition Across Benchmark and Autism-Related Datasets",
      "authors": [
        "Zineb Bougriche",
        "Amine Bohi",
        "Michał Tomaszewski"
      ],
      "abstract": "Facial Emotion Recognition (FER) is fundamental in computer vision, with applications in human-computer interaction, healthcare, and assistive technologies. Despite significant progress, FER remains challenging due to pose, illumination, occlusions, and subtle expression dynamics. In this paper, we propose MSAF-NeXt, a unified framework that integrates spatial alignment, hierarchical feature fusion, and lightweight attention within a ConvNeXt backbone to improve robustness in facial emotion recognition. Specifically, it combines a Spatial Transformer Network (STN) for facial alignment, an Efficient Channel Attention (ECA) module for feature refinement, and a Multi-Scale Attention Fusion (MSAF) strategy to fuse complementary semantic representations from multiple feature scales. Evaluated on FER2013 and through transfer learning on FERAC, a challenging autism-related FER dataset with limited, noisy, and highly imbalanced data, MSAF-NeXt achieves competitive benchmark performance and consistently improves after transfer learning, demonstrating robustness and adaptability across both standard and domain-specific scenarios.",
      "published": "2026-12-08T14:27:09Z",
      "abstract_url": "http://arxiv.org/abs/2612.13268v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13268v1",
      "categories": [
        "cs.CV",
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "A Randomized Framework for Validating Benchmark Contamination Claims",
      "authors": [
        "Amine Lbath",
        "Massih-Reza Amini"
      ],
      "abstract": "Benchmark questions can appear in a model's training data without affecting its evaluation performance. A model may see an item during training and not retain it. It may retain the item and still solve it by reasoning, giving the answer it would have given without exposure. Or it may rely on what it retained, which inflates its score. Contamination audits detect that an item was seen or retained and often conclude that the score is inflated. Yet this conclusion depends on how the same model would have scored without the item, which cannot be measured on a released model. We introduce TRACE (Target-Randomized Assessment of Contamination Effects), a method for estimating the effect of benchmark exposure directly. TRACE trains two copies of a model under the same recipe and assigns each benchmark item at random to one of them. Each item is therefore seen by one copy and withheld from the other. Comparing the two copies on the same item measures what the model retains of it and how much its accuracy changes. We evaluate TRACE across five pretrained models from four families and two benchmarks. In every model that keeps its held-out accuracy after training, exposure increases preference for the exposed solutions, showing that the model retains the items it was trained on. At high exposure, the models use what they retain, and exposure accounts for up to 18 points of their accuracy on the exposed items. At low exposure, retention remains measurable while accuracy shows no measurable change. These results suggest that detecting contamination is not sufficient to conclude that a benchmark score is inflated.",
      "published": "2026-12-08T14:19:22Z",
      "abstract_url": "http://arxiv.org/abs/2612.13256v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13256v1",
      "categories": [
        "cs.AI",
        "cs.LG"
      ]
    },
    {
      "title": "Evidence-State-Guided LLM Agent for Planetary Gear Fault Diagnosis",
      "authors": [
        "Shunan Luo",
        "Wanqiang Liu",
        "Yinbo Wang",
        "He Dai",
        "Xinhua Long"
      ],
      "abstract": "Planetary-gear fault diagnosis requires multiple signal-processing tools and physical interpretation to relate complex vibration features to gear kinematics and fault mechanisms. Such investigations typically depend on experts to select analyses and integrate their results into diagnostic judgments. This study develops an evidence-state-guided large language model (LLM) agent to coordinate this process. Following deterministic initialization, the LLM selects further examinations, interprets numerical results, and revises diagnostic hypotheses using accumulated evidence. The framework combines diagnostic context construction, controlled tool execution, and evidence-grounded hypothesis assessment. An evolving evidence state retains physical references, analytical observations, and their links to candidate hypotheses, guiding subsequent decisions and making diagnostic conclusions traceable. A recorded session demonstrates the workflow from initial signal examination to report generation. A process assessment of four LLM configurations across five diagnostic cases shows how the agents extend analyses, inspect frequency components, and adapt actions to tool feedback. Targeted inspections recover weak components omitted from broader summaries, whereas planning and adaptation to tool feedback prove more consistent than the interpretation of method boundaries and the use of counterevidence. These results demonstrate the feasibility of LLM-organized signal analysis and evidence synthesis for planetary-gear fault diagnosis, while highlighting the need for greater consistency between numerical evidence and diagnostic interpretation. Code and representative investigation reports are available at https://github.com/AnziiLuo/PlanetGearDiag-Agent.",
      "published": "2026-12-08T14:10:41Z",
      "abstract_url": "http://arxiv.org/abs/2612.13230v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13230v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "Securing LLM-Based Resume Parsing Systems from Adversarial Document Threats",
      "authors": [
        "Sai Yashwant",
        "Siddhartha Jain",
        "Shreyash Gupta",
        "Aswin Samayapurathan",
        "Shubham"
      ],
      "abstract": "Resume parsing systems increasingly combine local text extraction, optical character recognition (OCR), vision models, and large language models (LLMs) to transform heterogeneous documents into structured candidate profiles. This capability creates an untrusted-document boundary: an uploaded resume can contain instructions directed at an LLM, machine-readable text concealed from human reviewers, Unicode and encoding evasions, multilingual adversarial content, or sensitive personal data. We present SECURERESUME, a finalized multi-layer architecture that places container validation, hidden-content analysis, normalized prompt-injection screening, language-aware controls, personally identifiable information (PII) redaction, and post-extraction guardrails around the generative model. The system accepts PDF, Word, text, rich-text, and image inputs; supports native-text, OCR, and vision routing; and defines security policies for 14 languages. On 120 prompt-injected and 67 clean resumes, the final evaluation reports 85.83% injection recall, 100% precision, a 14.17% false-negative rate, and a 0% false-positive rate. Hidden-content blocking reaches 69.39% for camouflaged text and 86.84% for small-font text, while PII recall is 100% for email, 99.53% for phone numbers, and 98.68% for LinkedIn identifiers. In the 161-document field-accuracy evaluation, the security gate passes 157 resumes and blocks four: two with detected hidden keywords and two false-positive alarms. The security-enabled configuration achieves 87.64% field accuracy, 92.08% precision, and a 7.52% hallucination rate, compared with 87.45%, 91.18%, and 8.45%, respectively, with controls disabled. The results demonstrate that representation-aware, defense-in-depth controls can materially reduce adversarial-document risk while retaining high structured-extraction precision.",
      "published": "2026-12-08T14:07:50Z",
      "abstract_url": "http://arxiv.org/abs/2612.13226v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13226v1",
      "categories": [
        "cs.AI"
      ]
    },
    {
      "title": "EnMem: Experience as Intuitive Encoder Memory",
      "authors": [
        "Tianyi Li",
        "Wenxuan Dong",
        "Nan Wang",
        "Donger Luo",
        "Xinyun Zhang",
        "Hao Geng"
      ],
      "abstract": "LLM agents can retrieve rules or query generative memory models, yet still lack fast, internalized intuition for real-time action. Simply training experience into weights fails when rules shift conditionally: old habits are hard to erase, and continual updates turn overconfident or unstable. To separate rule editing from fast execution, we introduce EnMem (Experience as Intuitive Encoder Memory). EnMem marks invalid records inactive in an auditable Explicit Bank and periodically compiles active experience into a 435M cross-encoder with Brier training, flushing transient patches. In 20-39 ms with zero output tokens, one encoder supports local tool gating with any System 2 LLM and closed-loop candidate ranking. Across five runs under conditional policy shifts, EnMem leads mixed accuracy (89.5%) and selective coverage (91.8%), improves retention over naive fine-tuning (92.6% vs. 90.5%), curbs variance, and ports across five LLMs. On 15,274 lithography trials, it beats neural and tree surrogates (82.4% vs. 73.0%/78.4% Top-1) and accelerates closed-loop Calibre optimization by 10 rounds with 40% fewer failures, matching a 78-feature GBDT asymptotically.",
      "published": "2026-12-08T14:04:21Z",
      "abstract_url": "http://arxiv.org/abs/2612.13219v1",
      "pdf_url": "https://arxiv.org/pdf/2612.13219v1",
      "categories": [
        "cs.AI",
        "cs.AR",
        "cs.LG"
      ]
    }
  ]
};
