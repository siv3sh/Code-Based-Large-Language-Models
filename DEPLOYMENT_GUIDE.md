# 🚀 **Deployment Guide for Lab Exercise 7**

## 🌟 **Deployment Options**

### **1. 🏠 Local Deployment (Recommended for Development)**

#### **Quick Start**
```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
python deploy.py
```

#### **Manual Streamlit Run**
```bash
streamlit run streamlit_app.py
```

**Access at:** `http://localhost:8501`

---

### **2. ☁️ Streamlit Cloud (Recommended for Production)**

#### **Step 1: Prepare Your Repository**
```bash
# Initialize git if not already done
git init
git add .
git commit -m "Initial commit: Lab Exercise 7 - Code-Based LLMs"

# Create GitHub repository and push
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

#### **Step 2: Deploy to Streamlit Cloud**
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click "New app"
4. Select your repository
5. Set main file path: `streamlit_app.py`
6. Click "Deploy!"

**Benefits:**
- ✅ Free hosting
- ✅ Automatic updates
- ✅ Public URL
- ✅ No server management

---

### **3. 🐳 Docker Deployment**

#### **Create Dockerfile**
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

ENTRYPOINT ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

#### **Build and Run**
```bash
# Build image
docker build -t lab7-code-llms .

# Run container
docker run -p 8501:8501 lab7-code-llms
```

---

### **4. 🚂 Railway Deployment**

#### **Step 1: Install Railway CLI**
```bash
npm install -g @railway/cli
```

#### **Step 2: Deploy**
```bash
# Login to Railway
railway login

# Initialize project
railway init

# Deploy
railway up
```

---

### **5. 🎯 Heroku Deployment**

#### **Create Procfile**
```
web: streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
```

#### **Deploy Commands**
```bash
# Install Heroku CLI
# Create app
heroku create your-app-name

# Set buildpacks
heroku buildpacks:set heroku/python

# Deploy
git push heroku main
```

---

## 🔧 **Configuration Files**

### **Streamlit Configuration (`.streamlit/config.toml`)**
```toml
[server]
headless = true
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
```

### **Environment Variables**
```bash
# For production deployments
export STREAMLIT_SERVER_PORT=8501
export STREAMLIT_SERVER_ADDRESS=0.0.0.0
export STREAMLIT_SERVER_HEADLESS=true
```

---

## 📋 **Pre-Deployment Checklist**

### **✅ Code Quality**
- [ ] All imports are working
- [ ] No hardcoded paths
- [ ] Error handling implemented
- [ ] Logging configured

### **✅ Dependencies**
- [ ] `requirements.txt` is up to date
- [ ] All packages have version constraints
- [ ] No conflicting dependencies

### **✅ Configuration**
- [ ] Environment variables configured
- [ ] Config files are deployment-ready
- [ ] Ports and addresses are flexible

### **✅ Testing**
- [ ] App runs locally without errors
- [ ] All features work as expected
- [ ] Performance is acceptable

---

## 🚨 **Common Deployment Issues**

### **Port Already in Use**
```bash
# Find process using port 8501
lsof -i :8501

# Kill process
kill -9 <PID>
```

### **Import Errors**
```bash
# Check Python path
python -c "import sys; print(sys.path)"

# Install missing packages
pip install -r requirements.txt
```

### **Memory Issues**
```bash
# Check memory usage
free -h

# Restart with more memory allocation
```

---

## 🌐 **Post-Deployment**

### **Health Check**
```bash
# Test if app is responding
curl http://your-app-url/_stcore/health
```

### **Monitoring**
- Check Streamlit logs
- Monitor resource usage
- Set up alerts for errors

### **Updates**
```bash
# Pull latest changes
git pull origin main

# Restart application
# (Depends on deployment platform)
```

---

## 🎯 **Recommended Deployment Strategy**

### **Development Phase**
- **Local deployment** for testing and development
- Use `python deploy.py` for quick setup

### **Demo/Testing Phase**
- **Streamlit Cloud** for easy sharing and testing
- Free hosting, automatic updates

### **Production Phase**
- **Docker** for containerized deployment
- **Railway/Heroku** for managed hosting
- **AWS/GCP** for enterprise deployments

---

## 🎉 **Success Metrics**

### **Deployment Success**
- ✅ App accessible via URL
- ✅ All features working
- ✅ Performance acceptable
- ✅ Error handling working

### **User Experience**
- ✅ Fast loading times
- ✅ Responsive interface
- ✅ Clear error messages
- ✅ Intuitive navigation

---

**Ready to deploy your Code-Based LLMs application!** 🚀🤖🌐

Choose the deployment option that best fits your needs and get your app running in production!
