# 🏭 SQC Assistant – Statistical Quality Control Assistant for Precious Metals

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyQt5](https://img.shields.io/badge/PyQt5-UI-green.svg)](https://www.riverbankcomputing.com/software/pyqt/)
[![PowerBI](https://img.shields.io/badge/Power%20BI-Integration-yellow.svg)](https://powerbi.microsoft.com/)
[![License](https://img.shields.io/badge/license-MIT-orange.svg)](LICENSE)

**SQC Assistant** is a Windows desktop application for **Statistical Quality Control (SQC)** in the precious metals industry (Gold, Platinum, Palladium). It analyzes metal data, draws control charts, performs clustering, calculates buyer/seller risk, and pushes results directly to **Power BI** for professional management dashboards.

---

## ✨ Key Features

### 🔧 Desktop Application (PyQt5)
- Load CSV files containing metal attributes (weight, purity, density, dimensions, surface defects)
- Draw control charts with ±3 sigma limits
- Compute process capability indices (Cp, Cpk)
- K-Means clustering with silhouette score visualization
- Intelligent chatbot (rule‑based) with Persian & English support:
  - Averages, descriptive statistics, outliers, overall conclusions
  - Metal comparison (Gold, Platinum, Palladium)
  - Buyer/Seller risk analysis (0–100 score)
  - One-stage and two-stage sampling size determination
  - Comparison with standard values (one-sample t-test)

### ☁️ Power BI Integration
- Export data to CSV/Excel for manual upload
- Automatic data push via **REST API** (requires Azure AD configuration)
- Build dynamic management dashboards in Power BI

---

## 📦 Prerequisites (for development or source execution)

- **Operating System:** Windows 10 or 11 (64-bit)
- **Python 3.12** (versions 3.10–3.12 also work)  
  [Download from python.org](https://www.python.org/downloads/)
- **pip** (included with Python)
- **Git** (optional, for cloning the repository)
- **Microsoft Visual C++ Redistributable** (required for some libraries – usually pre-installed)

> **Note:** To build the final `Setup.exe` installer, you need **Inno Setup** and **PyInstaller** (instructions below).

---

## 🚀 Installation and Execution (from source)

### 1. Get the project

```cmd
git clone https://github.com/your-username/sqc-assistant.git
cd sqc-assistant

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt

python generate_dataset.py


pip install pytest pytest-cov
pytest tests/ -v


pytest tests/ --cov=src --cov=ai --cov=controllers --cov-report=html

graph TD
    A[Presentation Layer (GUI - PyQt5)] --> B[Control Layer (Controllers)]
    B --> C[Business Logic Layer (Core)]
    C --> D[Data Layer]
    
    subgraph "Presentation Layer"
        A1[Main Window]
        A2[Chat Widget]
        A3[Chart Widget]
    end
    
    subgraph "Control Layer"
        B1[AppController]
        B2[SQCAssistant]
    end
    
    subgraph "Business Logic Layer"
        C1[Data Processing]
        C2[Statistical Calculations]
        C3[ML Models]
        C4[Chat Engine]
    end
    
    subgraph "Data Layer"
        D1[CSV Files]
        D2[Saved Models]
        D3[Power BI API]
    end


flowchart TD
    A[Start] --> B[Get feature data]
    B --> C[Compute mean μ]
    C --> D[Compute std deviation σ]
    D --> E[Compute UCL = μ + 3σ]
    E --> F[Compute LCL = μ - 3σ]
    F --> G[Identify out-of-control points]
    G --> H[Plot chart with limits]
    H --> I[Return results]
    I --> J[End]


flowchart TD
    A[Start] --> B[Select features]
    B --> C[Standardize data]
    C --> D[Choose number of clusters K]
    D --> E[Initialize cluster centers]
    E --> F[Assign points to nearest center]
    F --> G[Recalculate centers]
    G --> H{Did centers change?}
    H -->|Yes| F
    H -->|No| I[Compute silhouette score]
    I --> J[Display clusters]
    J --> K[End]


flowchart TD
    A[Start] --> B[Get user query]
    B --> C[Convert to lowercase]
    C --> D[Search pattern list]
    D --> E{Pattern found?}
    E -->|Yes| F[Get action code]
    E -->|No| G[Return "I didn't understand"]
    F --> H{Action type?}
    H -->|STAT| I[Compute statistics]
    H -->|CHART| J[Draw chart]
    H -->|RISK| K[Risk analysis]
    H -->|SAMPLING| L[Sampling size]
    H -->|COMPARE| M[t-test]
    H -->|DEF| N[Show definition]
    I --> O[Return result]
    J --> O
    K --> O
    L --> O
    M --> O
    N --> O
    O --> P[End]


  flowchart TD
    A[Start] --> B[Compute average purity]
    B --> C[Compute average defects]
    C --> D[Compute weight coefficient of variation]
    D --> E[Check metal composition]
    E --> F[Calculate risk score]
    F --> G{Request type?}
    G -->|Buyer| H[Buy recommendation]
    G -->|Seller| I[Sell recommendation]
    H --> J[Display result with color coding]
    I --> J
    J --> K[End]


flowchart TD
    A[Start] --> B[Take first 30 samples]
    B --> C[Compute first-stage std deviation]
    C --> D[Define desired precision]
    D --> E[Compute final sample size]
    E --> F[Compare with available data]
    F --> G[Return result and recommendation]
    G --> H[End]


flowchart TD
    A[Start] --> B[Load Azure AD credentials]
    B --> C[Request access token]
    C --> D{Token obtained?}
    D -->|No| E[Show error]
    D -->|Yes| F[Check if dataset exists]
    F --> G{Exists?}
    G -->|No| H[Create new dataset]
    G -->|Yes| I[Get dataset ID]
    H --> I
    I --> J[Convert DataFrame to JSON]
    J --> K[Push data to Power BI]
    K --> L{Success?}
    L -->|No| M[Log error]
    L -->|Yes| N[Success message]
    M --> O[End]
    N --> O


sequenceDiagram
    participant U as User
    participant GUI as GUI (PyQt5)
    participant C as Controller
    participant D as Data Layer
    participant P as Processor
    
    U->>GUI: Load CSV file
    GUI->>C: Call load_data()
    C->>D: Read file
    D-->>C: Raw data
    C->>P: Process & clean
    P-->>C: Clean data
    C->>GUI: Display data
    
    U->>GUI: Request analysis
    GUI->>C: Analysis request
    C->>P: Execute algorithm
    P-->>C: Results
    C->>GUI: Show results
    
    U->>GUI: Chat query
    GUI->>C: get_chat_response()
    C->>P: Process query
    P-->>C: Response
    C->>GUI: Display response


