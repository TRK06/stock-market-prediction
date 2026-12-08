import os
from flask import Flask, render_template
from utils.db import init_db
from api.routes import api_bp

app = Flask(__name__)

# Register the API blueprint with prefix '/api'
app.register_blueprint(api_bp, url_prefix='/api')

@app.route('/')
def index():
    """
    Render the main glassmorphic stock dashboard.
    """
    return render_template('index.html')

def initialize_application():
    """
    Ensure directories exist and database is initialized.
    """
    os.makedirs('dataset', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('saved_model', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    # Initialize SQLite database
    init_db()

if __name__ == '__main__':
    # Prepare server directories and database
    initialize_application()
    
    # Run the development server
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
