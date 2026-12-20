# PCB review UI

The Space reads app/requirements.txt. The local UI uses a separate hash-locked export of these requirements. Keep the training and evaluation environments separate, especially the CUDA and TensorRT dependencies. The root app extra is a historical snapshot.

Regenerate from the repository root with uv, then review the diff. No training lock is resolved by this command.

~~~shell
uv --no-config pip compile app/requirements.txt --python-version 3.11 --universal --only-binary :all: --generate-hashes --no-header --no-annotate -o tools/ui/requirements.lock.txt
~~~

Use a fresh virtual environment for each Python version. After following the root quick start through the startup check, install pytest for the tests in that disposable environment.

~~~powershell
uv pip install --python $python pytest==9.2.0
& $python -m pytest -q tests/test_app_ui.py tests/test_app_inference.py tests/test_app_evidence.py tests/test_ui_lock.py
~~~

The startup check renders the recorded evidence interface. It does not authorize uploads or load a deployment model.
