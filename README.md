
# Conda env installation guide

conda create --prefix /gpfs/data/denizlab/Users/machlm03/.conda/envs/llamacpp python=3.11 -y

ln -s /gpfs/data/denizlab/Users/machlm03/.conda/envs/llamacpp ~/.conda/envs/llamacpp

conda activate llamacpp

python -m ipykernel install --user --name llamacpp --display-name llamacpp



# Using gpu node for further installation 

Make sure you have actiavte your env and then run

which gcc
which g++
gcc --version
g++ --version

which nvcc
nvcc --version

Resolve these issue

module load gcc11/11.3.0
module load cuda/12.6


# Intrallation
pip install --upgrade pip setuptools wheel cmake ninja

export CMAKE_BUILD_PARALLEL_LEVEL=1
export FORCE_CMAKE=1
export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_C_COMPILER=$(which gcc) -DCMAKE_CXX_COMPILER=$(which g++)"

pip install --no-cache-dir --verbose llama-cpp-python 2>&1 | tee llama_cpp_cuda_install.log


# test
python -c "from llama_cpp import Llama; print('llama-cpp-python installed successfully')"

# Model download
pip install -U huggingface_hub
hf download ggml-org/gemma-3-1b-it-GGUF \
  --include "*.gguf" \
  --local-dir /gpfs/data/denizlab/Users/machlm03/Summer2026/Models/gemma3_1b
  

hf download Qwen/Qwen3-Coder-Next-GGUF \
  --include "*Q4_K_M*.gguf" \
  --local-dir /gpfs/data/denizlab/Users/machlm03/Summer2026/Models/Qwen/qwen3_coder_next






# host it locally

pip install "llama-cpp-python[server]"

python -m llama_cpp.server \
  --model /gpfs/data/denizlab/Users/machlm03/Summer2026/Models/gemma3_1b/gemma-3-1b-it-f16.gguf \
  --n_gpu_layers -1 \
  --n_ctx 4096 \
  --host 127.0.0.1 \
  --port 8000




python -m llama_cpp.server \
  --model /gpfs/data/denizlab/Users/machlm03/Summer2026/Models/Qwen3-Coder-Next-Q4_K_M/Qwen3-Coder-Next-Q4_K_M-00001-of-00004.gguf \
  --n_gpu_layers -1 \
  --n_ctx 16384 \
  --host 127.0.0.1 \
  --port 8001


# Now open a new termminal and connect it with the same node, where the server is runing
export PYTHONNOUSERSITE=1
curl http://127.0.0.1:8000/v1/models

# Now test this for API calling 

Might need to install

pip install openai
python chat.py



# 1. Add paper/repo records
python src/ingest_pdf.py --pdf data/papers/medsam2.pdf --out data/knowledge_base.jsonl

#if you want to passmultiple fiels/directory
find data/papers -name "*.pdf" | while read pdf; do
    echo "Ingesting: $pdf"
    python src/ingest_pdf.py --pdf "$pdf" --out data/knowledge_base.jsonl
done



# 2. Fix duplicates/bad JSON if needed
python src/deduplicate_kb.py

# 3. Rebuild fresh index from the full JSONL file
python src/build_index.py

# 4. Run RAGcs r
python src/rag_agent.py

# 5 runing
python src/agent_controller2.py   --repo_report logs/medsam2_repo_report.json   --out logs/medsam2_agent_trace_v3.json   --max_steps 50

