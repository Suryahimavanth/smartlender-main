# Smart Lender

Smart Lender is a production-style loan approval prediction web app built with Flask and a trained machine learning pipeline. It now includes secure authentication, prediction history, CSV batch scoring, and a JSON API for integration with external systems.

## Highlights

- Secure login and registration with hashed passwords
- Persistent prediction history stored in SQLite
- Single applicant scoring with explainable risk levels
- CSV batch evaluation for multiple applicants
- REST-style prediction endpoint for apps and services
- Deployment-ready files for hosting platforms such as Render or Railway

## Setup

1. Create a Python virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model and save the pipeline:
   ```bash
   python train_model.py
   ```
4. Run the app:
   ```bash
   python app.py
   ```
5. Open `http://localhost:5000`

## Deployment notes

- Set a strong `SECRET_KEY` and optional `ADMIN_PASSWORD` in your environment.
- The app uses SQLite by default and can be switched to another database by setting `SMART_LENDER_DB`.
- For hosting, use the included `Procfile` and `runtime.txt` with Gunicorn.

## API example

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Gender":"Male","Married":"Yes","Dependents":"0","Education":"Graduate","Self_Employed":"No","ApplicantIncome":5000,"CoapplicantIncome":2000,"LoanAmount":120,"Loan_Amount_Term":360,"Credit_History":1,"Property_Area":"Urban"}'
```
