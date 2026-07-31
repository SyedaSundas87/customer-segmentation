# Mall Customer Segmentation

A live machine learning web application that predicts mall customer segments using K-Means clustering. This project uses a FastAPI backend that handles inference via a trained scikit-learn model and serves a responsive, modern HTML/CSS frontend directly.

### 🔗 Live Application Link: [customer-segmentation-30xl.onrender.com](https://customer-segmentation-30xl.onrender.com)

---

## 📸 Application Screenshot

![Application Screenshot](assets/screenshot.png)

---

## 🚀 Key Features

* **Real-time Inference**: Move the sliders for **Annual Income** and **Spending Score** and see the predicted segment instantly.
* **Interactive UI**: Clean, vintage-modern typography and controls designed with CSS variables, featuring smooth transitions.
* **Unified Single-Service Architecture**: FastAPI serves both the REST API endpoints and the static frontend, simplifying hosting and eliminating CORS configuration issues.
* **Trained ML Models**: Serialized using `joblib`, featuring a pre-trained `KMeans` model and a `StandardScaler`.

---

## 🛠️ Tech Stack

* **Machine Learning**: `scikit-learn`, `pandas`, `joblib`
* **Backend**: `FastAPI` (Python), `Uvicorn`
* **Frontend**: HTML5, Vanilla CSS, JavaScript (Fetch API)
* **Deployment**: Render

---

## 📊 Customer Segments Defined

The K-Means model is trained on the classic Mall Customer dataset and segments shoppers into 5 distinct categories:

1. **High Income, High Spender (Target Customers)**: High annual income and high spending behavior.
2. **High Income, Low Spender**: Careful shoppers who earn well but spend selectively.
3. **Low Income, High Spender**: Impulsive buyers who spend heavily despite lower incomes.
4. **Low Income, Low Spender**: Sensible shoppers with lower income and conservative spending.
5. **Average Income, Average Spender**: Balanced customers who fall in the middle range for both metrics.

---

## 💻 Running the Project Locally

### 1. Setup Environment
Ensure Python 3.10+ is installed. Clone the repository and navigate to the project directory:

```bash
cd mall-segmentation/app
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run FastAPI Web Server
```bash
uvicorn main:app --reload
```

Open your browser and navigate to:
* **Frontend App**: `http://127.0.0.1:8000`
* **API Documentation (Swagger UI)**: `http://127.0.0.1:8000/docs`

---

## ☁️ Deployment on Render

This project is configured for one-click deployment using `render.yaml`. 

If deploying manually via the Render Dashboard, create a new **Web Service** with the following settings:
* **Repository**: Connect this GitHub repo.
* **Root Directory**: `app`
* **Build Command**: `pip install -r requirements.txt`
* **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
* **Instance Type**: Free
