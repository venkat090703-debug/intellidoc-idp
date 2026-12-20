# Deploying IntelliDoc IDP on AWS

Three options, from quickest to most scalable. All of them use the same
Docker image built from the project's `Dockerfile`.

| Option | Services | Good for |
|---|---|---|
| A. Single EC2 + docker compose | EC2, S3, (RDS optional) | Demo / evaluation |
| B. ECS Fargate | ECR, ECS, ALB, S3, RDS | Production, auto-scaling |
| C. Hugging Face Spaces / Streamlit Cloud | none | Free public demo URL |

---

## 1. Create the S3 bucket for uploaded documents

```bash
aws s3 mb s3://intellidoc-<your-name>-docs --region ap-south-1
aws s3api put-public-access-block --bucket intellidoc-<your-name>-docs \
  --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
```

Uploaded files are stored as
`s3://<bucket>/documents/<yyyy>/<mm>/<document-id>/<file>` with
server-side encryption (AES-256).

## 2. IAM role (no access keys on the server)

Create an IAM role for EC2 (or an ECS task role) with this policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
    "Resource": "arn:aws:s3:::intellidoc-<your-name>-docs/*"
  }]
}
```

---

## Option A - one EC2 instance with docker compose

1. Launch an **Ubuntu 24.04** instance, type **t3.large** (2 vCPU, 8 GB;
   EasyOCR needs ~2 GB RAM), 30 GB disk, attach the IAM role above.
2. Security group: allow inbound TCP **8501** (UI) and **8000** (API)
   from your IP (or put an ALB / Nginx with HTTPS in front).
3. Install Docker and start the stack:

```bash
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker $USER && newgrp docker
git clone https://github.com/<your-user>/intellidoc-idp.git
cd intellidoc-idp
cat > .env <<'EOF'
IDP_STORAGE=s3
IDP_S3_BUCKET=intellidoc-<your-name>-docs
AWS_DEFAULT_REGION=ap-south-1
EOF
docker compose up -d --build
```

4. Open `http://<EC2-public-IP>:8501` (UI) and
   `http://<EC2-public-IP>:8000/docs` (API).

To use **Amazon RDS for PostgreSQL** instead of the bundled container,
set `DATABASE_URL=postgresql+psycopg2://user:pass@<rds-endpoint>:5432/idp`
in `.env` and remove the `db` service.

---

## Option B - ECS Fargate (scalable)

```bash
# 1. Push the image to ECR
aws ecr create-repository --repository-name intellidoc-idp
aws ecr get-login-password | docker login --username AWS \
    --password-stdin <account>.dkr.ecr.ap-south-1.amazonaws.com
docker build -t intellidoc-idp .
docker tag intellidoc-idp:latest <account>.dkr.ecr.ap-south-1.amazonaws.com/intellidoc-idp:latest
docker push <account>.dkr.ecr.ap-south-1.amazonaws.com/intellidoc-idp:latest
```

2. Create an **RDS PostgreSQL** database (db.t4g.micro is enough).
3. Create two ECS services from the same image (2 vCPU / 4 GB each):
   * `api`: command `uvicorn api.main:app --host 0.0.0.0 --port 8000`
   * `ui`: default command (Streamlit on 8501), env
     `IDP_API_URL=http://<api-load-balancer>`
   * env for both: `DATABASE_URL`, `IDP_STORAGE=s3`, `IDP_S3_BUCKET`
     (put the DB password in **Secrets Manager**).
4. Put an **Application Load Balancer** in front (health checks:
   `/health` for the API, `/_stcore/health` for the UI) and enable
   **auto-scaling** on CPU (e.g. target 60 %). OCR is CPU-bound, so
   horizontal scaling of the API tasks scales throughput linearly.

---

## Option C - free public URL

* **Streamlit Community Cloud**: push to a public GitHub repo, then
  *New app* -> repo -> `app.py`. `requirements.txt` and `packages.txt`
  (Tesseract) are picked up automatically.
* **Hugging Face Spaces**: create a *Docker* Space and push this repo;
  add `app_port: 8501` to the Space README front-matter.

## Monitoring

* CloudWatch Logs collects container stdout (FastAPI logs every
  processed document with its type and time).
* `GET /api/v1/documents/stats` gives totals and the review backlog.
