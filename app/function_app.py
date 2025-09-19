import azure.functions as func
import json
import logging
import os
import time
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from azure.ai.agents.models import AzureFunctionStorageQueue, AzureFunctionTool

app = func.FunctionApp()


# Name of the queues to get and send the function call messages
input_queue_name = "input"
output_queue_name = "output"

# Function to initialize the agent client and the tools Azure Functions that the agent can use
def initialize_client_and_agent():
    # Create a project client using the project endpoint from local.settings.json
    # Check if we have a user-assigned managed identity client ID
    managed_identity_client_id = os.environ.get("PROJECT_ENDPOINT__clientId")
    
    if managed_identity_client_id:
        # Use user-assigned managed identity
        credential = DefaultAzureCredential(managed_identity_client_id=managed_identity_client_id)
        logging.info(f"Using user-assigned managed identity with client ID: {managed_identity_client_id}")
    else:
        # Use default credential chain (for local development)
        credential = DefaultAzureCredential()
        logging.info("Using default credential chain")
    
    project_client = AIProjectClient(
        credential=credential,
        endpoint=os.environ["PROJECT_ENDPOINT"]
    )
    logging.info("Successfully created AI Project client")

    # Get the connection string from local.settings.json
    storage_connection_string = os.environ["STORAGE_CONNECTION__queueServiceUri"]

    # Define the Azure Function tool
    azure_function_tool = AzureFunctionTool(
        name="GetWeather",
        description="Get the weather in a location.",
        parameters={
            "type": "object",
            "properties": {
                "location": { "type": "string", "description": "The location to look up." },
            },
            "required": [ "location" ],
        },
        input_queue=AzureFunctionStorageQueue(
            queue_name=input_queue_name,
            storage_service_endpoint=storage_connection_string,
        ),
        output_queue=AzureFunctionStorageQueue(
            queue_name=output_queue_name,
            storage_service_endpoint=storage_connection_string
        )
    )

    # Create an agent with the Azure Function tool to get the weather
    agent = project_client.agents.create_agent(
        model="gpt-4.1-mini",
        name="azure-function-agent-get-weather",
        instructions="You are a helpful support agent. Answer the user's questions to the best of your ability.",
        tools=azure_function_tool.definitions,
    )
    logging.info(f"Created agent, agent ID: {agent.id}")

    return project_client, agent

@app.route(route="prompt", auth_level=func.AuthLevel.FUNCTION)
def prompt(req: func.HttpRequest) -> func.HttpResponse:
    logging.info('Python HTTP trigger function processed a request.')

    # Get the prompt and optional thread_id from the request body
    req_body = req.get_json()
    prompt = req_body.get('Prompt')
    thread_id = req_body.get('ThreadId')

    # Initialize the agent client
    project_client, agent = initialize_client_and_agent()

    # Use existing thread if thread_id is provided, otherwise create a new one
    if thread_id:
        try:
            # Verify the thread exists by attempting to get it
            thread = project_client.agents.threads.get(thread_id=thread_id)
            logging.info(f"Using existing thread: {thread_id}")
        except Exception as e:
            logging.warning(f"Could not find thread {thread_id}: {e}")
            # Create a new thread if the specified one doesn't exist
            thread = project_client.agents.threads.create()
            logging.info(f"Created new thread: {thread.id}")
    else:
        # Create a new thread
        thread = project_client.agents.threads.create()
        logging.info(f"Created new thread: {thread.id}")

    try:
        # Send the prompt to the agent
        message = project_client.agents.messages.create(
            thread_id=thread.id,
            role="user",
            content=prompt,
        )
        logging.info(f"Created message, message ID: {message.id}")

        # Run the agent
        run = project_client.agents.runs.create(thread_id=thread.id, agent_id=agent.id)
        # Monitor and process the run status
        while run.status in ["queued", "in_progress", "requires_action"]:
            time.sleep(1)
            run = project_client.agents.runs.get(thread_id=thread.id, run_id=run.id)

            if run.status not in ["queued", "in_progress", "requires_action"]:
                break

        logging.info(f"Run finished with status: {run.status}")

        if run.status == "failed":
            logging.error(f"Run failed: {run.last_error}")

        messages = project_client.agents.messages.list(thread_id=thread.id)
        logging.info(f"Messages: {messages}")

        # Get the last message from the agent
        last_msg = None
        for data_point in messages:
            if data_point['role'] == "assistant":
                last_msg = data_point['content'][-1]
                logging.info(f"Last Message: {last_msg.text.value}")
                break
        
        # Prepare response (moved outside of try-finally to use the last_msg variable)
        response_text = last_msg.text.value if last_msg else "No response from agent"
        
        # Prepare response with thread_id
        response_data = {
            "response": response_text,
            "ThreadId": thread.id
        }
        
    finally:
        # Delete the agent once done - this will execute regardless of success or exceptions
        try:
            if agent and agent.id:
                project_client.agents.delete_agent(agent.id)
                logging.info("Deleted agent")
        except Exception as cleanup_error:
            logging.error(f"Error cleaning up agent: {cleanup_error}")

    return func.HttpResponse(json.dumps(response_data, ensure_ascii=False), mimetype="application/json")

# Function to get the weather
@app.function_name(name="GetWeather")
@app.queue_output(arg_name="outputQueueItem",  queue_name=output_queue_name, connection="STORAGE_CONNECTION")
@app.queue_trigger(arg_name="msg", queue_name=input_queue_name, connection="STORAGE_CONNECTION") 
def process_queue_message(msg: func.QueueMessage,  outputQueueItem: func.Out[str]) -> None:
    logging.info('Python queue trigger function processed a queue item')

    messagepayload = json.loads(msg.get_body().decode('utf-8'))
    # correlation_idは書き換えないでください！エージェントにToolUseの返却値を返すために必要です。
    correlation_id = messagepayload['CorrelationId']

    # ここより下が実装箇所です #

    # ToolUseの説明文で定義したlocationフィールド
    location = messagepayload['location']

    # このツールの返す文字列。Valueの中に文字列を入れる形で書いてください。
    result_message = {
        'Value': 'Weather is 74 degrees and sunny in ' + location,
        'CorrelationId': correlation_id  # CorrelationIdは必ず含めてください！
    }

    # これ以降はお決まりの処理 #
    outputQueueItem.set(json.dumps(result_message).encode('utf-8'))

    logging.info(f"Sent message to queue: {output_queue_name} with message {result_message}")
