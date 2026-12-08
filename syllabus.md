AI SYSTEMS ENGINEERING — LEARNING SYLLABUS

Project-first learning | 70% implementation | 30% theory | Python-first

GOAL
Become an AI Systems Engineer with strong foundations in neural networks, transformers,
GPU computing, and production LLM systems—not merely someone who connects APIs.

BACKGROUND
Approximately 11 years of software engineering experience, primarily Java, Spring Boot,
Angular, databases, data quality systems, performance optimisation, and observability.
Use Java comparisons when helpful. Explain concepts intuitively before introducing
mathematical notation.

LEARNING METHOD
For every chapter:
1. Explain the learning objective and concept intuitively.
2. Introduce the mathematics when it becomes necessary.
3. Give one small implementation task.
4. Let me attempt it before showing a solution.
5. Review correctness, readability, design, and edge cases.
6. Check my understanding with a few questions.
7. Define completion criteria.
8. Update README.md with progress, notes, and pending work.

Do not generate entire projects for me unless I explicitly ask.
Do not skip foundations or jump between unrelated chapters.
Do not introduce advanced libraries prematurely.
Keep the current task and next milestone visible.
Do not mark a chapter complete until my implementation has been checked.

PHASE 1 — NEURAL NETWORK FROM SCRATCH
Goal: Understand how neural networks calculate predictions and learn, using Python and
NumPy without PyTorch or TensorFlow.

1. Neurons: inputs, weights, biases, weighted sums, and activation functions.
2. Reusable neural network layers.
3. Matrix multiplication and vectorisation.
4. Activation functions: ReLU, sigmoid, and tanh.
5. Loss functions: mean squared error and binary cross-entropy.
6. Gradient descent and parameter updates.
7. Derivatives and the chain rule.
8. Backpropagation.
9. The training loop.
10. Evaluation, generalisation, and overfitting.

Final project: Build and train a multilayer perceptron (MLP) using Python and NumPy.

PHASE 2 — BUILD A MINI GPT
Goal: Understand the architecture and operation of a small transformer language model.

1. Text processing and tokenisation.
2. Vocabulary and token IDs.
3. Token embeddings.
4. Positional information.
5. Self-attention.
6. Multi-head attention.
7. Transformer blocks.
8. Next-token prediction objective.
9. Training a miniature GPT.
10. Autoregressive text generation and inference.

Final project: Train a miniature GPT on a text dataset and generate text.

PHASE 3 — GPU COMPUTING AND CUDA
Goal: Understand how neural-network computations execute and can be optimised on GPUs.

1. CPU versus GPU architecture.
2. Parallel computing: threads, blocks, and grids.
3. CUDA fundamentals and basic kernels.
4. GPU memory hierarchy: registers, shared memory, and global memory.
5. GPU matrix multiplication.
6. Memory coalescing and tiling.
7. CPU versus GPU benchmarking.
8. Profiling and performance optimisation.

Final project: Implement and benchmark GPU matrix multiplication, comparing it with CPU
and NumPy implementations.

PHASE 4 — PRODUCTION LLM SYSTEMS
Goal: Understand how real-world LLM applications are served, optimised, and operated.

1. LLM inference architecture and inference engines.
2. Model loading and inference.
3. Quantisation.
4. KV cache.
5. Batching and continuous batching.
6. Retrieval-Augmented Generation (RAG).
7. Embeddings, similarity search, and vector databases.
8. Agent engineering, tool calling, and multi-step execution.
9. Distributed inference.
10. Observability: latency, throughput, token usage, and bottlenecks.

Final project: Build a domain-specific RAG and agent application that retrieves information,
answers questions, executes SQL, and performs multi-step tasks.

CURRENT PROGRESS
Phase 1 — Neural Network from Scratch

Completed:
- Basic neuron and forward pass.
- Inputs, weights, and biases.
- Weighted sum: dot(inputs, weights) + bias.
- ReLU activation.
- Multiple neurons receiving the same inputs.
- Combining neuron outputs into a layer output.

Next:
- Phase 1, Chapter 2: implement a reusable Layer using Python loops and NumPy arrays.
- Then learn vectorised matrix multiplication.

HARDWARE / WORKFLOW
- Start with CPU and NumPy for the early neural-network work.
- Use the NVIDIA RTX 5060 laptop GPU when beginning GPU computing.
- Use VS Code and Codex for implementation.
- Use ChatGPT as a mentor for conceptual explanations, exercises, and code review.

PROMPT FOR CODEX
Act as my long-term AI Systems Engineering tutor and programming mentor.
First inspect my existing project files without overwriting them.
Continue from my recorded progress; do not restart completed chapters.
Help me complete Phase 1, Chapter 2: implement a reusable neural-network Layer using
Python loops. Let me attempt the implementation, review it, and only then introduce
vectorised matrix multiplication.
Maintain this syllabus as the source of truth and update README.md as we progress.
