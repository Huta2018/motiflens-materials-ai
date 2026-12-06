# MotifLens 🔬
### AI-Powered Motif-Guided Materials Discovery

**Live Demo:** https://motiflens-materials-ai.onrender.com

**GitHub Repository:** https://github.com/Huta2018/motiflens-materials-ai

**Author:** Huta Banjade, Ph.D. | Computational Physics | Materials Informatics | AI/ML

---

## Overview

MotifLens is an AI-powered materials research platform designed to streamline materials discovery, structural motif analysis, and scientific literature exploration.

The application combines scientific data processing, materials informatics, and an AI research assistant to help researchers explore materials properties and relevant scientific publications.

Built using Python, Streamlit, the OpenAI API, Materials Project, and OpenAlex, MotifLens demonstrates end-to-end development of a scientific AI application, from data integration to public cloud deployment.

![MotifLens Banner](app/assets/motiflens_banner.png)

## Live Application

**[Launch MotifLens AI Research Platform](https://motiflens-materials-ai.onrender.com)**

Explore materials properties, investigate crystal structural motifs, retrieve related literature, and ask materials science questions using the AI Research Assistant.

The public demo runs on Render. Some features depend on external API availability and configured credentials.

## Key Features

### 1. Materials Discovery and Screening
- Explore materials using properties such as band gap, formation energy, and energy above hull.
- Filter and compare candidate materials.
- Integrate materials data from the Materials Project API.
- Explore processed materials datasets.

### 2. Crystal Structure and Motif Analysis
- Analyze local atomic coordination environments.
- Explore structural motifs and crystal chemistry.
- Use structural information to support materials research.
- Connect scientific domain knowledge with computational analysis.

### 3. Scientific Literature Exploration
- Retrieve research publication metadata using OpenAlex.
- Explore literature associated with materials.
- Examine abstracts, publication years, and DOI links when available.
- Support literature-informed materials discovery.

### 4. Agentic AI Research Assistant
- Developed using the OpenAI Responses API.
- Supports natural-language materials science queries.
- Uses function calling and tool orchestration.
- Integrates specialized materials, motif, and literature services.
- Generates research-oriented explanations.

### 5. Data Processing and Caching
- Modular Python data-processing pipelines.
- Structured materials and literature datasets.
- Reusable caching mechanisms.
- Local sample-data fallbacks for demonstration and testing.

### 6. Cloud Deployment
- Interactive Streamlit frontend.
- GitHub-based version control.
- Render cloud hosting.
- Environment-variable configuration for API credentials.
- Automated deployment from the GitHub repository.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Generative AI | OpenAI API, LLMs, Responses API |
| Agentic AI | Function Calling, Tool Orchestration |
| Scientific Computing | Materials Project API, Crystal Structure Analysis |
| Literature Data | OpenAlex API |
| Data Engineering | Pandas, Python Data Pipelines, Caching |
| Data Platforms | Databricks, PySpark, Lakehouse Concepts (related development) |
| Frontend | Streamlit |
| Cloud Deployment | Render |
| Version Control | Git, GitHub |
| Database Development | PostgreSQL Schema, psycopg |

## Application Architecture

```text
                    USER / RESEARCHER
                           |
                           v
                 STREAMLIT INTERFACE
                     app/app.py
                           |
             +-------------+-------------+
             |                           |
             v                           v
      MATERIALS DATA              AI RESEARCH ASSISTANT
      EXPLORATION                     app/agent.py
             |                           |
             |                  OPENAI RESPONSES API
             |                           |
             |              +------------+------------+
             |              |            |            |
             v              v            v            v
       CANDIDATE        MATERIALS     LITERATURE     MOTIF
       SCREENING         SERVICE       SERVICE      SERVICE
             |              |            |            |
             v              v            v            v
       SAMPLE DATA     MATERIALS       OPENALEX     STRUCTURAL
           CSV         PROJECT API       API        ANALYSIS
```

The current deployed interface uses processed sample datasets, while the AI assistant has separate tools for live data retrieval and analysis.

Databricks-related pipeline development is part of the broader project experience; a production Databricks-to-Render integration has not yet been verified.

## Project Structure

```text
motiflens-materials-ai/
|
|-- app/
|   |-- app.py
|   |-- agent.py
|   |-- materials_service.py
|   |-- motif_service.py
|   |-- literature_service.py
|   |-- cache_service.py
|   |-- data_access.py
|   |-- assets/
|
|-- data/
|   |-- sample/
|   |-- cache/
|
|-- notebooks/
|   |-- 01_materials_project_test.py
|   |-- 02_literature_pipeline.py
|   |-- motiflens_agent_analytics.py
|
|-- sql/
|   |-- schema.sql
|
|-- requirements.txt
|-- .env.example
|-- README.md
```

## Installation and Local Development

Clone the repository:

```bash
git clone https://github.com/Huta2018/motiflens-materials-ai.git
cd motiflens-materials-ai
```

Create a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Configure environment variables:

```bash
cp .env.example .env
```

Set the necessary credentials in your local `.env` file.

Example:

```dotenv
OPENAI_API_KEY=your_openai_secret_key
MP_API_KEY=your_materials_project_api_key
```

Never commit real API secrets to GitHub.

Run the application:

```bash
streamlit run app/app.py
```

## Render Deployment

The application is deployed as a Python web service on Render.

**Build Command:**

```bash
pip install -r requirements.txt
```

**Start Command:**

```bash
streamlit run app/app.py --server.address 0.0.0.0 --server.port $PORT
```

Environment variables, including `OPENAI_API_KEY`, are configured securely in Render.

**Live URL:**

https://motiflens-materials-ai.onrender.com

## Data Sources

### Materials Project
Provides scientific materials-property and crystal-structure information.

### OpenAlex
Provides scholarly publication metadata for literature exploration.

### Processed Sample Datasets
Support reproducible materials screening and demonstration workflows.

## Related Databricks Experience

Related development work explores:

- Databricks Lakehouse architecture.
- Bronze, Silver, and Gold data-processing layers.
- PySpark-based data transformation.
- Structured materials and scientific literature datasets.
- Data engineering workflows for scientific machine learning.

These capabilities are part of the broader development effort and are not represented as fully integrated into the current Render deployment.

## Development Roadmap

- [x] Develop materials screening interface.
- [x] Implement AI Research Assistant.
- [x] Integrate materials and literature retrieval services.
- [x] Deploy Streamlit application on Render.
- [x] Configure OpenAI API authentication.
- [ ] Complete comprehensive end-to-end testing.
- [ ] Validate Databricks pipeline integration.
- [ ] Add application screenshots and demonstrations.
- [ ] Improve API usage controls and error handling.
- [ ] Expand analytics and scientific validation.

## Research Disclaimer

MotifLens is an exploratory materials research application. Materials data and AI-generated responses should be verified against original scientific sources before use in research or engineering decisions.

## Author

**Huta Banjade, Ph.D.**

Computational Physics | Scientific Machine Learning | Materials Informatics | Generative AI

This independent portfolio project demonstrates the integration of scientific computing, data engineering, AI agent development, and cloud-based application deployment.

---

**[Try the Live MotifLens Application](https://motiflens-materials-ai.onrender.com)**
