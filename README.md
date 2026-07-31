# Mall Customer Segmentation — Deployment Guide

This turns your notebook into a live, deployed portfolio project:
**Notebook → Saved Model → FastAPI Backend → Render → Frontend**

## What's in this folder

```
mall-segmentation/
├── model/
│   ├── Mall_Customers.csv     ← your dataset
│   ├── train_model.py         ← trains + saves the model
│   ├── scaler.pkl             ← generated after running train_model.py
│   ├── kmeans_model.pkl       ← generated after running train_model.py
│   └── cluster_names.pkl      ← generated after running train_model.py
├── app/
│   ├── main.py                ← the FastAPI backend
│   ├── requirements.txt       ← Python dependencies for Render
│   ├── scaler.pkl             ← copy of trained model (already here)
│   ├── kmeans_model.pkl       ← copy of trained model (already here)
│   └── cluster_names.pkl      ← copy of trained model (already here)
├── frontend/
│   └── index.html             ← simple frontend to test the API
└── render.yaml                ← Render deployment config
```

I've already run `train_model.py` for you and copied the resulting
`.pkl` files into `app/`, so everything here is ready to deploy as-is.
If you ever change your notebook/clustering logic later, just re-run
`train_model.py` and copy the new `.pkl` files into `app/` again.

---

## Step 1 — Understand what "notebook → model" actually means

A Jupyter notebook is great for *exploring*, but you can't deploy a
notebook itself. What you deploy is the **trained model's output** —
in scikit-learn, that means the fitted `StandardScaler` and `KMeans`
objects, saved to disk with `joblib`. That's exactly what
`train_model.py` does — it's your notebook's logic, minus the
plots/exploration, ending in `joblib.dump(...)` instead of `plt.show()`.

## Step 2 — Test the backend locally first

Before deploying anywhere, always confirm it works on your own machine:

```bash
cd app
pip install -r requirements.txt
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000/docs** in your browser — FastAPI
auto-generates an interactive test page. Try the `/predict` endpoint
with a sample income/spending score. If you see a JSON response with
a `segment_name`, it's working.

## Step 3 — Push this project to GitHub

Render deploys from a GitHub repo, so:

```bash
cd mall-segmentation
git init
git add .
git commit -m "Mall customer segmentation API"
```

Then create a new repository on GitHub (via the website), and push:

```bash
git remote add origin https://github.com/YOUR_USERNAME/mall-segmentation.git
git branch -M main
git push -u origin main
```

## Step 4 — Deploy the backend on Render

1. Go to **render.com** and sign in (you can sign in with GitHub).
2. Click **New +** → **Web Service**.
3. Connect your GitHub repo (`mall-segmentation`).
4. Render should auto-detect `render.yaml` and pre-fill the settings.
   If not, set these manually:
   - **Root Directory:** `app`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** Free
5. Click **Create Web Service**. Render will build and deploy — this
   takes a few minutes the first time.
6. Once live, Render gives you a public URL like:
   `https://mall-segmentation-api.onrender.com`
7. Test it by visiting `https://mall-segmentation-api.onrender.com/docs`
   in your browser — you should see the same interactive docs page.

**Note on the free tier:** Render's free web services "spin down"
after ~15 minutes of no traffic, and the next request takes ~30–60
seconds to "wake up." This is normal and fine for a portfolio project
— just don't be surprised by the first slow request.

## Step 5 — Connect the frontend to your live API

Open `frontend/index.html` and find this line near the bottom:

```js
const API_BASE_URL = "http://127.0.0.1:8000";
```

Replace it with your real Render URL:

```js
const API_BASE_URL = "https://mall-segmentation-api.onrender.com";
```

That's the only change needed — the frontend is a single static
HTML file, no build step required.

## Step 6 — Deploy the frontend

You have two easy free options:

**Option A — Render Static Site (keeps everything in one place)**
1. In Render, click **New +** → **Static Site**.
2. Connect the same GitHub repo.
3. Set **Root Directory** to `frontend`.
4. **Build Command:** leave blank. **Publish Directory:** `.`
5. Deploy — you'll get a public URL for your frontend too.

**Option B — Netlify or Vercel (drag-and-drop, even simpler)**
1. Go to app.netlify.com/drop (no account needed for a quick test).
2. Drag the `frontend` folder onto the page.
3. It gives you a live URL instantly.

Either way, once deployed, open the frontend URL, move the sliders,
click "Find Segment" — it calls your live Render API and shows the
predicted customer segment.

## Step 7 — Add it to your portfolio

Good things to include on your project page:
- Link to the live frontend
- Link to the GitHub repo
- Link to the API docs (`/docs` endpoint — recruiters like seeing a
  real interactive API)
- The silhouette score chart, showing you *validated* your choice of
  5 clusters rather than guessing

---

## Troubleshooting

**Frontend says "Couldn't reach the model API"**
- Check `API_BASE_URL` in `index.html` matches your Render URL exactly
  (no trailing slash).
- Render free tier sleeps — the first request after inactivity can
  take up to a minute. Try again after waiting.
- Open your Render URL's `/docs` page directly — if that doesn't
  load, the backend itself is down, not a frontend issue.

**Render build fails**
- Check the Render build logs (visible in the dashboard) — usually
  a `requirements.txt` version mismatch. Try removing exact version
  pins (e.g. use `fastapi` instead of `fastapi==0.115.0`) and letting
  Render pick compatible versions.

**Predictions look wrong / all customers land in one cluster**
- Make sure `scaler.pkl` and `kmeans_model.pkl` in `app/` are the
  ones generated by `train_model.py` — if you edit the notebook's
  clustering logic later, re-run `train_model.py` and re-copy the
  `.pkl` files into `app/`.
