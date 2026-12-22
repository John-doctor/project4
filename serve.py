"""Start the Project 4 website: python serve.py -> http://127.0.0.1:8000"""
import uvicorn

if __name__ == '__main__':
    uvicorn.run('web_app:app', host='127.0.0.1', port=8000)
