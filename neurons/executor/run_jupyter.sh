#!/bin/sh
set -e

# Universal Python and Jupyter installation script
# Supports: Alpine (apk), Ubuntu/Debian (apt), CentOS/RHEL (yum/dnf), Arch (pacman)
#
# Usage: ./run_jupyter.sh [--password=PASSWORD] [--port=PORT] [--help]
#   --password: Jupyter password (required)
#   --port: Jupyter port (default: 8888)
#   --help: Show this help message

# Default values
JUPYTER_PORT=8888
JUPYTER_PASSWORD=""
JUPYTER_RESTART_SCRIPT=/tmp/lium-jupyter-restart.sh

# Parse command line arguments
parse_arguments() {
    while [ $# -gt 0 ]; do
        case $1 in
            --password=*)
                JUPYTER_PASSWORD="${1#*=}"
                shift
                ;;
            --port=*)
                JUPYTER_PORT="${1#*=}"
                shift
                ;;
            --help|-h)
                echo "Usage: $0 [--password=PASSWORD] [--port=PORT] [--help]"
                echo "  --password: Jupyter password (required)"
                echo "  --port: Jupyter port (default: 8888)"
                echo "  --help: Show this help message"
                exit 0
                ;;
            *)
                echo "Unknown option: $1"
                echo "Use --help for usage information"
                exit 1
                ;;
        esac
    done
    
    # Validate required parameters
    if [ -z "$JUPYTER_PASSWORD" ]; then
        echo "Error: --password is required"
        echo "Use --help for usage information"
        exit 1
    fi
}

# Function to detect package manager
detect_package_manager() {
    echo "Detecting Linux distribution and package manager..." >&2
    if command -v apk >/dev/null 2>&1; then
        echo "apk"
    elif command -v apt >/dev/null 2>&1; then
        echo "apt"
    elif command -v dnf >/dev/null 2>&1; then
        echo "dnf"
    elif command -v yum >/dev/null 2>&1; then
        echo "yum"
    elif command -v pacman >/dev/null 2>&1; then
        echo "pacman"
    elif command -v zypper >/dev/null 2>&1; then
        echo "zypper"
    else
        echo "unknown"
    fi
}

apt_install_packages() {
    apt-get update
    apt-get install -y python3 python3-dev python3-pip python3-venv build-essential bash
}

# The pod's SSH bootstrap installs tools with apt in the background, under the same lock: without
# it, either install fails on the other's dpkg lock, or ours installs from lists the other just narrowed to main.
# A bounded wait that ends in "Error:" on stderr, so the validator reports the failure instead of a dead Jupyter.
# shortcut: an image without flock (util-linux) runs unlocked as before; add a mkdir lock if one turns up
apt_locked() {
    lock="${LIUM_RUN_DIR:-/run}/lium-apt.lock"
    wait_secs="${LIUM_APT_LOCK_WAIT_SECS:-300}"
    if ! command -v flock >/dev/null 2>&1; then
        apt_install_packages
        return
    fi
    (
        if ! flock -w "$wait_secs" 9; then
            echo "Error: another apt install in the pod still holds $lock after ${wait_secs}s" >&2
            exit 1
        fi
        apt_install_packages
    ) 9>> "$lock"
}

# Install system packages function
install_system_packages() {
    pkg_manager=$(detect_package_manager)
    
    if [ "$pkg_manager" = "unknown" ]; then
        echo "Error: Could not detect package manager. This script supports:"
        echo "  - Alpine (apk)"
        echo "  - Ubuntu/Debian (apt)"
        echo "  - CentOS/RHEL (yum/dnf)"
        echo "  - Arch (pacman)"
        echo "  - openSUSE (zypper)"
        exit 1
    fi
    
    echo "Detected package manager: $pkg_manager"
    
    # Install system packages based on package manager
    case $pkg_manager in
        "apk")
            echo "Installing packages with apk (Alpine)..."
            apk update
            apk add --no-cache python3 python3-dev py3-pip build-base linux-headers gcc g++ make bash
            ;;
        "apt")
            echo "Installing packages with apt (Ubuntu/Debian)..."
            apt_locked
            ;;
        "dnf")
            echo "Installing packages with dnf (Fedora/CentOS 8+)..."
            dnf install -y python3 python3-devel python3-pip gcc gcc-c++ make bash
            ;;
        "yum")
            echo "Installing packages with yum (CentOS/RHEL)..."
            yum install -y python3 python3-devel python3-pip gcc gcc-c++ make bash
            ;;
        "pacman")
            echo "Installing packages with pacman (Arch)..."
            pacman -Syu --noconfirm python python-pip base-devel bash
            ;;
        "zypper")
            echo "Installing packages with zypper (openSUSE)..."
            zypper install -y python3 python3-devel python3-pip gcc gcc-c++ make bash
            ;;
        *)
            echo "Error: Unsupported package manager: $pkg_manager"
            exit 1
            ;;
    esac
    
    echo "Verifying installation..."
    python3 --version
}

# Function to install Python packages with pip using virtual environment
install_python_packages() {
    echo "Installing Python packages with pip using virtual environment..."
    
    # Create virtual environment
    echo "Creating virtual environment at /opt/jupyter-env..."
    python3 -m venv /opt/jupyter-env
    
    # Activate virtual environment
    echo "Activating virtual environment..."
    . /opt/jupyter-env/bin/activate
    
    # Upgrade pip in virtual environment
    echo "Upgrading pip..."
    pip install --upgrade pip
    
    # Install Jupyter and common packages
    # Jupyter stack is pinned: an unpinned upstream release on 2026-05-04 added
    # strict preferred_dir/root_dir validation that broke pod startup (DAH-2050).
    echo "Installing Jupyter and Python packages..."
    pip install \
        jupyter \
        jupyterlab==4.5.7 \
        jupyter-server==2.18.0 \
        notebook==7.5.6 \
        ipykernel==7.2.0 \
        matplotlib \
        numpy \
        pandas \
        requests

    echo "Verifying installation..."
    /opt/jupyter-env/bin/jupyter --version
}

# Install Python and Jupyter if needed
install_python_jupyter() {
    if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import venv, ensurepip' >/dev/null 2>&1; then
        echo "Python or venv support not found. Installing system packages and Python..."
        install_system_packages
    else
        echo "Python is already installed."
    fi

    install_python_packages
}

# Detect available shell for Jupyter terminal
detect_shell() {
    if command -v bash >/dev/null 2>&1; then
        echo "/bin/bash"
    elif command -v sh >/dev/null 2>&1; then
        echo "/bin/sh"
    else
        echo "/bin/sh"  # fallback
    fi
}

# The ports, in hex, on which the process of this /proc directory listens; fails if its open files cannot be read
listening_ports() {
    sockets=$(ls -l "$1/fd" 2>/dev/null) || true  # a file closed while ls reads fails it too, the rest is still good
    case "$sockets" in *" -> "*) ;; *) return 1 ;; esac
    cat /proc/net/tcp /proc/net/tcp6 2>/dev/null | while read -r _ address _ state _ _ _ _ _ inode _; do
        [ "$state" = 0A ] || continue
        case "$sockets" in *"socket:[$inode]"*) echo "${address##*:}" ;; esac
    done
}

# A rebooted pod keeps its files, so the executor may already have started the old token's Jupyter on this port; the new
# one would then move to the next port, where the pod's link does not lead
stop_previous_jupyter() {
    hex_port=$(printf '%04X' "$JUPYTER_PORT")
    for signal in TERM TERM TERM TERM TERM KILL; do
        pids=$(for cmdline in $(grep -ls '/opt/jupyter-env/bin/[j]upyter' /proc/[0-9]*/cmdline); do
            # the program Python runs, not a renter's process that only names this path
            tr '\0' '\n' < "$cmdline" | sed -n 2p | grep -qxE '/opt/jupyter-env/bin/jupyter(-lab)?' || continue
            ports=$(listening_ports "${cmdline%/cmdline}") || {
                # another user's open files: only if that user listens on the port, then the --port check below decides
                uid=$(sed -n 's/^Uid:[^0-9]*[0-9]*[^0-9]*\([0-9]*\).*/\1/p' "${cmdline%/cmdline}/status") || continue
                grep -qE ":$hex_port +[0-9A-F]+:0000 +0A +[^ ]+ +[^ ]+ +[^ ]+ +$uid " /proc/net/tcp /proc/net/tcp6 || continue
            }
            if [ -n "$ports" ]; then
                echo "$ports" | grep -qx "$hex_port" || continue
            else
                # still starting, or its files are unreadable: it takes the port it was given
                tr '\0' '\n' < "$cmdline" | grep -qxF -e "--port=$JUPYTER_PORT" || continue
            fi
            echo "$cmdline"
        done 2>/dev/null | cut -d/ -f3) || true
        [ -n "$pids" ] || return 0
        kill -s "$signal" $pids 2>/dev/null || true
        sleep 1
    done
}

# Start jupyter lab
start_jupyter() {
    echo "Starting Jupyter Lab on port $JUPYTER_PORT..."
    
    # Install Python/Jupyter if needed
    install_python_jupyter
    
    # Detect available shell
    shell_cmd=$(detect_shell)
    echo "Using shell: $shell_cmd"

    # each pod's Jupyter has its own path; the validator builds the link with the same one (docker_service._jupyter_url)
    jupyter_path=$(printf %s "$JUPYTER_PASSWORD" | python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest()[:32])')
    
    # DAH-6379: the launch is kept as a root-only script; a pod restart keeps the container's files but not its
    # processes, and the executor runs this script on the pod's start, so Jupyter is back with the same token and port
    (umask 077; cat > "$JUPYTER_RESTART_SCRIPT" <<EOF
#!/bin/sh
nohup /opt/jupyter-env/bin/jupyter lab \\
    --allow-root \\
    --no-browser \\
    --port=$JUPYTER_PORT \\
    --ip=0.0.0.0 \\
    --FileContentsManager.delete_to_trash=False \\
    --ServerApp.terminado_settings='{"shell_command":["$shell_cmd"]}' \\
    --IdentityProvider.token='$JUPYTER_PASSWORD' \\
    --ServerApp.base_url=/$jupyter_path/ \\
    --ServerApp.root_dir=/root \\
    --ServerApp.tornado_settings='{"max_body_size": 536870912}' \\
    --ServerApp.log_level=ERROR \\
    --LabApp.log_level=ERROR \\
    > /jupyter.log 2>&1 &
EOF
    )
    # after the write: a restart by the executor from here on already uses the new token
    stop_previous_jupyter
    sh "$JUPYTER_RESTART_SCRIPT"
    
    # Wait a moment for Jupyter to start
    sleep 3
    
    # Check if Jupyter is actually running and accessible
    if pgrep -f "jupyter.*lab" > /dev/null || pgrep -f "/opt/jupyter-env/bin/jupyter" > /dev/null; then
        echo "✅ Jupyter Lab started successfully on port $JUPYTER_PORT"
        echo "Access Jupyter at: http://localhost:$JUPYTER_PORT/$jupyter_path/"
        echo ""
        echo "Available commands:"
        echo "  - /opt/jupyter-env/bin/python3"
        echo "  - /opt/jupyter-env/bin/jupyter"
        echo "  - /opt/jupyter-env/bin/jupyter lab"
        echo "  - /opt/jupyter-env/bin/jupyter notebook"
    else
        echo "Error: ❌ Failed to start Jupyter Lab" >&2
        echo "Check logs: cat /jupyter.log" >&2
        exit 1
    fi
}

# Parse command line arguments
parse_arguments "$@"

# Start Jupyter
start_jupyter