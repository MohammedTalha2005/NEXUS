from flask import Flask, render_template, request, jsonify, make_response
import requests
import os
import time
import mlflow
from dotenv import load_dotenv

load_dotenv()

# Initialize MLflow tracking URI and experiment
mlflow_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
if mlflow_tracking_uri.startswith("sqlite:///"):
    db_path = mlflow_tracking_uri.replace("sqlite:///", "")
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir, exist_ok=True)

mlflow.set_tracking_uri(mlflow_tracking_uri)
mlflow.set_experiment("NEXUS_Research_Assistant")

app = Flask(__name__)

def log_mlflow_run(model_name, max_tokens, latency, prompt_tokens, completion_tokens, total_tokens, system_prompt, user_prompt, response_text, status):
    try:
        with mlflow.start_run() as run:
            # Parameters
            mlflow.log_param("model", model_name)
            mlflow.log_param("max_tokens", max_tokens)
            mlflow.log_param("status", status)
            
            # Metrics
            mlflow.log_metric("latency_seconds", latency)
            mlflow.log_metric("prompt_tokens", prompt_tokens)
            mlflow.log_metric("completion_tokens", completion_tokens)
            mlflow.log_metric("total_tokens", total_tokens)
            
            # Tags (Previews, max 250 characters to avoid MLflow limit issues)
            mlflow.set_tag("user_prompt_preview", user_prompt[:250] + ("..." if len(user_prompt) > 250 else ""))
            mlflow.set_tag("system_prompt_preview", system_prompt[:250] + ("..." if len(system_prompt) > 250 else ""))
            mlflow.set_tag("run_type", "chat_request")
            
            # Artifacts (Full texts)
            mlflow.log_text(system_prompt, "system_prompt.txt")
            mlflow.log_text(user_prompt, "user_prompt.txt")
            mlflow.log_text(response_text, "response.txt")
    except Exception as e:
        app.logger.error(f"Failed to log run to MLflow: {e}")

@app.route("/")
def index():
    response = make_response(render_template("index.html"))
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route("/api/chat", methods=["POST"])
def chat():
    start_time = time.time()
    data = request.json
    api_key = data.pop("api_key", os.environ.get("GEMINI_API_KEY"))
        
    system_prompt = data.get("system", "") + "\n\nThe current date is March 18, 2026. Prioritize recent data up to 2026, do not artificially stop at 2023."
    user_prompt = data.get("messages", [{"content": ""}])[0]["content"]
    model_name = data.get("model", "gemini-2.5-flash")
    max_tokens = data.get("max_tokens", 4000)
    
    gemini_payload = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}]
            }
        ],
        "tools": [
            {
                "googleSearch": {}
            }
        ],
        "generationConfig": {
            "maxOutputTokens": max_tokens
        }
    }
    
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    
    # Track metrics for logging
    latency = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    text_content = ""
    status = "SUCCESS"
    
    try:
        response = requests.post(
            url,
            headers=headers,
            json=gemini_payload,
            timeout=120
        )
        latency = time.time() - start_time
        res_json = response.json()
        
        if response.status_code != 200:
            error_msg = res_json.get("error", {}).get("message", "Unknown error from Gemini API")
            status = f"ERROR_{response.status_code}"
            
            # Log failure run to MLflow
            log_mlflow_run(
                model_name=model_name,
                max_tokens=max_tokens,
                latency=latency,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_text=f"API Error {response.status_code}: {error_msg}",
                status=status
            )
            
            return jsonify({"error": {"message": error_msg}}), response.status_code
            
        try:
            text_content = res_json["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError):
            text_content = "Failed to parse response from Gemini: " + str(res_json)
            status = "PARSE_ERROR"
        
        # Parse usageMetadata for tokens
        usage = res_json.get("usageMetadata", {})
        prompt_tokens = usage.get("promptTokenCount", 0)
        completion_tokens = usage.get("candidatesTokenCount", 0)
        total_tokens = usage.get("totalTokenCount", 0)
        
        # Log successful run to MLflow
        log_mlflow_run(
            model_name=model_name,
            max_tokens=max_tokens,
            latency=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_text=text_content,
            status=status
        )
        
        # Return in the format expected by the frontend code (Anthropic style)
        formatted_response = {
            "content": [{"type": "text", "text": text_content}]
        }
        return jsonify(formatted_response), 200
        
    except requests.exceptions.RequestException as e:
        latency = time.time() - start_time
        error_msg = str(e)
        status = "REQUEST_EXCEPTION"
        
        # Log failure run to MLflow
        log_mlflow_run(
            model_name=model_name,
            max_tokens=max_tokens,
            latency=latency,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_text=f"RequestException: {error_msg}",
            status=status
        )
        
        return jsonify({"error": {"message": error_msg}}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

