# CROSS-CITY-DENGUE-OUTBREAK-RISK-MODELING-


# Dengue Streamlit Dashboard

This repository contains a Streamlit-based dashboard for dengue data visualization and analysis.

## Project Setup Guide

Follow these steps to set up and run the dengue dashboard after cloning or downloading this GitHub repository.

---

## 1. Clone the Repository

Open **Command Prompt**, **PowerShell**, or **Git Bash**, then run:

```bash
git clone YOUR_GITHUB_REPO_LINK
```

Example:

```bash
git clone https://github.com/your-username/your-repository-name.git
```

After cloning, go inside the project folder:

```bash
cd your-repository-name
```

---

## 2. Check the Project Files

Make sure the project folder contains the important files:

```bash
streamlit_app.py
requirements.txt
```

The repository may also include additional folders or files for datasets, images, models, or dashboard assets.

---

## 3. Create a Virtual Environment

Inside the project folder, run:

```bash
python -m venv venv
```

This creates a virtual environment named `venv`.

---

## 4. Activate the Virtual Environment

### For PowerShell

Run:

```powershell
venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation, run this first:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the virtual environment again:

```powershell
venv\Scripts\Activate.ps1
```

If activation works, your terminal should show something like this:

```powershell
(venv) PS C:\Users\emman\Desktop\dengue_streamlit_dashboard>
```

### For Command Prompt

Run:

```cmd
venv\Scripts\activate
```

### For Git Bash

Run:

```bash
source venv/Scripts/activate
```

---

## 5. Install the Required Packages

After activating the virtual environment, install the required dependencies:

```bash
pip install -r requirements.txt
```

Wait until the installation finishes.

---

## 6. Run the Streamlit Dashboard

Start the dashboard using:

```bash
streamlit run streamlit_app.py
```

Streamlit should automatically open the dashboard in your browser.

If it does not open automatically, copy the local URL shown in the terminal. It usually looks like this:

```text
http://localhost:8501
```

Paste the URL into your browser.

---

## 7. Stop the Dashboard

To stop the running dashboard, go back to the terminal and press:

```text
CTRL + C
```

---

## Troubleshooting

### Python is not recognized

Check if Python is installed:

```bash
python --version
```

If Python is not installed, install it first, then restart your terminal.

### Pip install is not working

Try upgrading pip:

```bash
python -m pip install --upgrade pip
```

Then run:

```bash
pip install -r requirements.txt
```

### Streamlit command is not recognized

Make sure your virtual environment is activated, then install Streamlit:

```bash
pip install streamlit
```

After that, run:

```bash
streamlit run streamlit_app.py
```

---

## Important Notes

- Always activate the virtual environment before running the dashboard.
- Make sure you are inside the correct project folder before running any commands.
- Do not delete the `requirements.txt` file because it is needed to install the project dependencies.
- If you upload this project to GitHub, avoid uploading the `venv` folder. It is better to recreate the virtual environment on each computer.

