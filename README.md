# 🤖 Lab Exercise 7: Code-Based Large Language Models

## 🎯 **Project Overview**

This project implements and analyzes the performance of LLM Models on Code-Based Large Language Models. It compares:

- **CodeBERT**: A code-specialized language model
- **BERT**: A general-purpose language model

On tasks including:
- Code completion
- Bug detection
- Text classification
- Text completion

## 🚀 **Quick Start**

### **Local Deployment**
```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
python deploy.py
```

### **Direct Streamlit Run**
```bash
streamlit run streamlit_app.py
```

## 📁 **Project Structure**

```
lab7/
├── streamlit_app.py          # Main Streamlit application
├── src/                      # Core implementation
│   ├── data_preprocessing.py # Data preprocessing modules
│   ├── code_llm.py          # CodeBERT implementation
│   ├── general_llm.py       # BERT implementation
│   ├── evaluation.py        # Evaluation metrics
│   └── main.py              # Main execution script
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
├── .streamlit/               # Streamlit configuration
│   └── config.toml          # App settings
└── deploy.py                 # Deployment script
```

## 🌐 **Access the Application**

Once deployed, open your browser and go to: **http://localhost:8501**

## 🎯 **Key Features**

- **Interactive UI**: User-friendly Streamlit interface
- **Custom Input**: Test with your own code and text
- **Model Comparison**: Clear visualization of performance differences
- **Real-time Analysis**: Immediate feedback on model capabilities
- **Educational Insights**: Understanding of model specialization

## 🔧 **Technical Requirements**

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- Streamlit 1.28+

## 📊 **What You'll Learn**

- **Model Specialization**: Why CodeBERT excels at code tasks
- **Domain Knowledge**: How pre-training affects performance
- **Task Alignment**: When to use specialized vs general models
- **Performance Metrics**: CodeBLEU, Accuracy, F1-Score analysis

## 🚀 **Deployment Options**

### **Local Development**
- Run `python deploy.py` for local testing
- Access at `http://localhost:8501`

### **Streamlit Cloud**
- Push to GitHub
- Connect to Streamlit Cloud
- Automatic deployment

### **Other Platforms**
- Heroku
- Railway
- Docker containers

## 🎓 **Learning Objectives**

✅ Implement and fine-tune transformer-based models  
✅ Compare specialized vs general-purpose models  
✅ Evaluate performance using multiple metrics  
✅ Understand domain specialization benefits  
✅ Create interactive educational interfaces  

---

**Ready to explore the world of Code-Based Large Language Models!** 🎉🤖🔍

