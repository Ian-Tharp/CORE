FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install Python dependencies (all have wheels, so no compiler is needed)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create non-root user
RUN useradd -m -u 1000 mcp && chown -R mcp:mcp /app

# Switch to non-root user
USER mcp

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "mcp_registry_service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"] 