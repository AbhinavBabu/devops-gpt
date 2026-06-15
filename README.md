# 🤖 DevOpsGPT — AI-Powered DevOps Assistant

> Built with **Python · Streamlit · LangChain · AWS Bedrock (Amazon Nova Lite) · Boto3**

DevOpsGPT is an intelligent DevOps assistant that combines a ChatGPT-style chat interface with three specialised AI tools, orchestrated by a LangChain agent running on Amazon Bedrock.

---

## ✨ Features

| Tool | Trigger | What it does |
|---|---|---|
| 🏗️ **Terraform Generator** | Describe infrastructure | Generates `main.tf`, `variables.tf`, `outputs.tf` |
| 📋 **Log Analyzer** | Paste log output | Root cause, severity (CRITICAL→INFO), fixes |
| 📈 **Monitoring Advisor** | Share metrics | Per-metric analysis + prioritised recommendations |

---

## 🗂️ Project Structure

```
devops-gpt/
├── app.py                  # Streamlit UI + LangChain agent
├── tools/
│   ├── __init__.py
│   ├── terraform_tool.py   # Terraform Generator
│   ├── log_tool.py         # Log Analyzer
│   └── monitoring_tool.py  # Monitoring Advisor
├── generated/              # Auto-created Terraform files land here
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone / navigate to the project

```bash
cd devops-gpt
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure AWS credentials

DevOpsGPT reads credentials from environment variables (or your default AWS profile).

```bash
# Option A – Environment variables
export AWS_REGION=us-east-1
export AWS_ACCESS_KEY_ID=AKIAxxxxxxxxxxxxxxxxx
export AWS_SECRET_ACCESS_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

# Option B – AWS CLI profile (already configured)
export AWS_PROFILE=my-profile
export AWS_REGION=us-east-1
```

> **Required IAM permissions:** `bedrock:InvokeModel` on `amazon.nova-lite-v1:0`

#### Enable Amazon Nova Lite in Bedrock

1. Open the [AWS Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Go to **Model access** → **Manage model access**
3. Enable **Amazon Nova Lite**
4. Click **Save changes**

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** 🎉

---

## 🧠 How the Agent Works

```
User Message
     │
     ▼
LangChain Tool-Calling Agent  (Amazon Nova Pro on Bedrock)
     │
     ├── terraform_generator  →  Saves .tf files to generated/
     ├── log_analyzer         →  Returns structured markdown report
     └── monitoring_advisor   →  Returns metric table + recommendations
```

The agent automatically selects the right tool based on the user's intent — no manual tool selection required.

---

## 💬 Example Prompts

### Terraform Generator
```
Generate Terraform code for an ECS Fargate cluster with an ALB,
auto-scaling, and RDS PostgreSQL in us-east-1
```

### Log Analyzer
```
Analyse these logs:
2024-01-15 14:23:01 ERROR - OOMKilled: container exceeded memory limit (512Mi)
2024-01-15 14:23:01 ERROR - Pod crash-loop detected: back-off 5m0s restarting
2024-01-15 14:23:02 FATAL - Kubernetes node NotReady: disk pressure
```

### Monitoring Advisor
```
Analyse: CPU: 91%, Memory: 87%, Disk: 72%, 
Network Out: 950 Mbps, Error Rate: 3.8%, p99 Latency: 2800ms,
DB Connections: 490/500
```

---

## 🔧 Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `AWS_REGION` | `us-east-1` | AWS region for Bedrock |
| `AWS_ACCESS_KEY_ID` | — | AWS access key (if not using profile) |
| `AWS_SECRET_ACCESS_KEY` | — | AWS secret key |
| `AWS_PROFILE` | — | Named AWS CLI profile |

---

## 📁 Generated Terraform Files

Each Terraform generation run creates a timestamped folder:

```
generated/
└── vpc-public-private-subnets_20240115_143022/
    ├── main.tf
    ├── variables.tf
    └── outputs.tf
```

---

## 🛠️ Tech Stack

- **[Streamlit](https://streamlit.io/)** – Chat UI
- **[LangChain](https://python.langchain.com/)** – Agent orchestration & tool-calling
- **[langchain-aws](https://python.langchain.com/docs/integrations/chat/bedrock/)** – `ChatBedrock` integration
- **[AWS Bedrock](https://aws.amazon.com/bedrock/)** – Amazon Nova Lite LLM
- **[Boto3](https://boto3.amazonaws.com/v1/documentation/api/latest/index.html)** – AWS SDK

---

## 📄 License

MIT — feel free to use, modify, and distribute.
