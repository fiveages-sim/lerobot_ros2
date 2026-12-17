#!/usr/bin/env bash
# lerobot_ros2 环境配置与激活（由 init.sh source）

LR_ENV_DEFAULT_BACKEND="uv"
LR_ENV_DEFAULT_CONDA_NAME="lerobot-ros2"
LR_ENV_DEFAULT_UV_VENV=".venv"
# 独立训练/导出环境；setup-infer-env 可补齐在线推理接口。
# NumPy 2 与系统 cv_bridge ABI 不兼容，不能与编排环境混装。
LR_ENV_DEFAULT_UV_TRAIN_VENV=".venv-train"
# lerobot 版本：与 README / .fa-env.toml.example 保持一致（0.5.1）。
# SDG 用 .venv-train 安装 PyPI 版本；纯编排 .venv 不要求 LeRobot。
LR_ENV_DEFAULT_LEROBOT_VERSION="0.5.1"

LR_ENV_BACKEND_OVERRIDE="${LR_ENV_BACKEND_OVERRIDE:-}"
LR_ENV_BACKEND=""
LR_ENV_CONDA_NAME=""
LR_ENV_UV_VENV=""
LR_ENV_UV_TRAIN_VENV=""
LR_ENV_ROS2_WORKSPACE=""
LR_ENV_FASIM_ISAAC_ROOT=""
LR_ENV_LEROBOT_VERSION=""

lr_env_root_dir() {
  if [[ -n "${LR_ENV_ROOT_DIR:-}" ]]; then
    echo "$LR_ENV_ROOT_DIR"
    return 0
  fi
  echo "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
}

lr_env_config_paths() {
  local root
  root="$(lr_env_root_dir)"
  echo "${root}/.fa-env.local.toml"
  echo "${root}/.fa-env.toml"
}

lr_env_primary_config_file() {
  local path
  while IFS= read -r path; do
    if [[ -f "$path" ]]; then
      echo "$path"
      return 0
    fi
  done < <(lr_env_config_paths)
  echo ""
}

lr_env_ensure_config_file() {
  local root cfg example
  root="$(lr_env_root_dir)"
  cfg="${root}/.fa-env.toml"
  if [[ -f "$cfg" ]]; then
    return 0
  fi
  example="${root}/.fa-env.toml.example"
  if [[ -f "$example" ]]; then
    cp "$example" "$cfg"
    return 0
  fi
  cat > "$cfg" <<'EOF'
# lerobot_ros2 运行时环境配置

backend = "uv"

[uv]
venv = ".venv"
train_venv = ".venv-train"

[lerobot]
version = "0.5.1"

[ros2]
# workspace = "~/ros2_ws"

[fasim]
# isaac_root = "~/libraries/FaSim-Isaac"
EOF
}

lr_env_toml_get() {
  local file="$1"
  local section="${2:-}"
  local key="$3"
  local current_section=""
  local line k v

  [[ -f "$file" ]] || return 1

  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"
    line="$(echo "$line" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    [[ -n "$line" ]] || continue

    if [[ "$line" =~ ^\[(.+)\]$ ]]; then
      current_section="${BASH_REMATCH[1]}"
      continue
    fi

    if [[ "$line" != *"="* ]]; then
      continue
    fi

    k="$(echo "${line%%=*}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    v="$(echo "${line#*=}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//; s/^"//; s/"$//; s/^'\''//; s/'\''$//')"

    if [[ "$current_section" == "$section" && "$k" == "$key" && -n "$v" ]]; then
      echo "$v"
      return 0
    fi
  done < "$file"
  return 1
}

lr_env_expand_path() {
  local p="$1"
  local root
  root="$(lr_env_root_dir)"
  p="${p/#\~/$HOME}"
  if [[ "$p" != /* ]]; then
    echo "${root}/${p}"
  else
    echo "$p"
  fi
}

lr_env_python_is_conda() {
  local py_path="$1"
  [[ "$py_path" == *miniconda* || "$py_path" == *anaconda* || "$py_path" == *conda* ]] && return 0
  return 1
}

lr_env_python_version_matches() {
  local py_path="$1"
  local want_version="$2"
  local actual=""
  [[ -x "$py_path" ]] || return 1
  actual="$("$py_path" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)"
  [[ "$actual" == "$want_version" ]]
}

lr_env_resolve_system_python() {
  local want_version="${1:-3.12}"
  local candidate resolved
  local -a candidates=()

  candidates=(
    "/usr/bin/python${want_version}"
    "/usr/local/bin/python${want_version}"
  )

  local ros_distro="${ROS_DISTRO:-jazzy}"
  if [[ -x "/opt/ros/${ros_distro}/bin/python3" ]]; then
    candidates+=("/opt/ros/${ros_distro}/bin/python3")
  fi

  if command -v "python${want_version}" >/dev/null 2>&1; then
    candidates+=("$(command -v "python${want_version}")")
  fi
  if command -v python3 >/dev/null 2>&1; then
    candidates+=("$(command -v python3)")
  fi

  for candidate in "${candidates[@]}"; do
    [[ -n "$candidate" ]] || continue
    resolved="$(readlink -f "$candidate" 2>/dev/null || echo "$candidate")"
    lr_env_python_is_conda "$resolved" && continue
    lr_env_python_version_matches "$resolved" "$want_version" || continue
    echo "$resolved"
    return 0
  done

  return 1
}

lr_env_create_uv_venv() {
  local want_version="$1"
  local venv_path="$2"
  local python_exe=""

  # **不加 --system-site-packages**：rclpy / cv_bridge / cv2 等 ROS 包由
  # `source /opt/ros/jazzy/setup.bash` 通过 PYTHONPATH 提供，与 venv 无关。
  # 加了反而会把系统 numpy/opencv 混进来，和 venv 里的版本打架。
  # 这样 venv 与系统 ROS 完全隔离，别人 clone 后按 README source ROS 即可。
  if python_exe="$(lr_env_resolve_system_python "$want_version")"; then
    echo ">>> 使用系统解释器: $python_exe"
    uv venv --python "$python_exe" "$venv_path"
    return 0
  fi

  echo ">>> WARN: 未找到 Python ${want_version} 的系统解释器，回退为 uv 托管的 Python ${want_version}"
  uv venv --python "$want_version" "$venv_path"
}

lr_env_load_config() {
  local root="${1:-}"
  local cfg=""
  local file_val=""
  local user_backend="${LR_ENV_BACKEND_OVERRIDE:-}"

  if [[ -n "$root" ]]; then
    LR_ENV_ROOT_DIR="$root"
  fi
  root="$(lr_env_root_dir)"

  LR_ENV_BACKEND="$LR_ENV_DEFAULT_BACKEND"
  LR_ENV_CONDA_NAME="$LR_ENV_DEFAULT_CONDA_NAME"
  LR_ENV_UV_VENV="$LR_ENV_DEFAULT_UV_VENV"
  LR_ENV_UV_TRAIN_VENV="$LR_ENV_DEFAULT_UV_TRAIN_VENV"
  LR_ENV_ROS2_WORKSPACE=""
  LR_ENV_FASIM_ISAAC_ROOT=""
  LR_ENV_LEROBOT_VERSION="$LR_ENV_DEFAULT_LEROBOT_VERSION"

  lr_env_ensure_config_file
  # 先加载共享配置，再逐项应用本地覆盖。
  local cfgs=()
  [[ -f "$root/.fa-env.toml" ]] && cfgs+=("$root/.fa-env.toml")
  [[ -f "$root/.fa-env.local.toml" ]] && cfgs+=("$root/.fa-env.local.toml")
  # 兜底：若上面都没有，用原来的探测逻辑
  if [[ ${#cfgs[@]} -eq 0 ]]; then
    cfg="$(lr_env_primary_config_file)"
    [[ -n "$cfg" ]] && cfgs+=("$cfg")
  fi

  for cfg in "${cfgs[@]}"; do
    file_val="$(lr_env_toml_get "$cfg" "" "backend" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_BACKEND="$file_val"

    file_val="$(lr_env_toml_get "$cfg" "conda" "name" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_CONDA_NAME="$file_val"

    file_val="$(lr_env_toml_get "$cfg" "uv" "venv" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_UV_VENV="$file_val"

    file_val="$(lr_env_toml_get "$cfg" "uv" "train_venv" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_UV_TRAIN_VENV="$file_val"

    file_val="$(lr_env_toml_get "$cfg" "ros2" "workspace" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_ROS2_WORKSPACE="$file_val"

    file_val="$(lr_env_toml_get "$cfg" "fasim" "isaac_root" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_FASIM_ISAAC_ROOT="$file_val"

    file_val="$(lr_env_toml_get "$cfg" "lerobot" "version" 2>/dev/null || true)"
    [[ -n "$file_val" ]] && LR_ENV_LEROBOT_VERSION="$file_val"
  done

  if [[ -n "$user_backend" ]]; then
    LR_ENV_BACKEND="$user_backend"
  fi
}

lr_env_uv_venv_path() {
  lr_env_expand_path "${LR_ENV_UV_VENV:-$LR_ENV_DEFAULT_UV_VENV}"
}

lr_env_uv_train_venv_path() {
  lr_env_expand_path "${LR_ENV_UV_TRAIN_VENV:-$LR_ENV_DEFAULT_UV_TRAIN_VENV}"
}

lr_env_set_toml_value() {
  local file="$1"
  local section="$2"
  local key="$3"
  local value="$4"
  local tmp
  local in_target=0 found=0 replaced=0 line
  lr_env_ensure_config_file
  [[ -f "$file" ]] || return 1
  tmp="$(mktemp "$file.XXXXXX")" || return 1
  if [[ -z "$section" ]]; then
    in_target=1
    found=1
  fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ "$line" =~ ^[[:space:]]*\[([^]]+)\] ]]; then
      if (( in_target && !replaced )); then
        printf '%s = "%s"\n' "$key" "$value" >>"$tmp"
        replaced=1
      fi
      in_target=0
      if [[ "${BASH_REMATCH[1]}" == "$section" ]]; then
        in_target=1
        found=1
      fi
    fi
    if [[ "$in_target" == 1 && "$line" =~ ^[[:space:]]*${key}[[:space:]]*= ]]; then
      printf '%s = "%s"\n' "$key" "$value" >>"$tmp"
      replaced=1
    else
      printf '%s\n' "$line" >>"$tmp"
    fi
  done <"$file"
  if (( !found )); then
    printf '\n[%s]\n' "$section" >>"$tmp"
  fi
  if (( !replaced )); then
    printf '%s = "%s"\n' "$key" "$value" >>"$tmp"
  fi
  mv "$tmp" "$file"
}

lr_env_set_backend() {
  local new_backend="$1"
  local cfg
  case "$new_backend" in
    conda|uv) ;;
    *)
      echo "backend 必须是 conda 或 uv"
      return 1
      ;;
  esac
  lr_env_ensure_config_file
  cfg="$(lr_env_primary_config_file)"
  lr_env_set_toml_value "$cfg" "" "backend" "$new_backend"
  LR_ENV_BACKEND="$new_backend"
  echo ">>> 已设置 backend=$new_backend（$cfg）"
}

lr_env_set_ros2_workspace() {
  local ws_path="$1"
  local cfg
  lr_env_ensure_config_file
  cfg="$(lr_env_primary_config_file)"
  lr_env_set_toml_value "$cfg" "ros2" "workspace" "$ws_path"
  LR_ENV_ROS2_WORKSPACE="$ws_path"
}

lr_env_set_fasim_isaac_root() {
  local isaac_path="$1"
  local cfg
  lr_env_ensure_config_file
  cfg="$(lr_env_primary_config_file)"
  lr_env_set_toml_value "$cfg" "fasim" "isaac_root" "$isaac_path"
  LR_ENV_FASIM_ISAAC_ROOT="$isaac_path"
}

lr_env_is_ros_system_package() {
  local pkg="$1"
  pkg="${pkg%%\[*}"
  case "$pkg" in
    rclpy|ros2-robot-interface|ros2_robot_interface|cv-bridge|cv_bridge) return 0 ;;
    *-msgs) return 0 ;;
  esac
  return 1
}

lr_env_pyproject_pypi_deps() {
  local pyproject="$1"
  local line pkg

  [[ -f "$pyproject" ]] || return 0

  while IFS= read -r line || [[ -n "$line" ]]; do
    line="$(echo "$line" | sed 's/^[[:space:]]*//;s/[[:space:]]*,$//;s/^"//;s/"$//')"
    [[ -z "$line" || "$line" == "["* || "$line" == "]"* ]] && continue
    pkg="${line%%[<>=!~;]*}"
    pkg="$(echo "$pkg" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
    [[ -z "$pkg" ]] && continue
    if lr_env_is_ros_system_package "$pkg"; then
      continue
    fi
    echo "$line"
  done < <(
    awk '
      /^dependencies = \[/ { in_deps=1; next }
      in_deps && /^\]/ { in_deps=0; next }
      in_deps { print }
    ' "$pyproject"
  )
}

lr_env_safe_source_setup() {
  local setup_script="$1"
  local label="${2:-$setup_script}"

  [[ -f "$setup_script" ]] || return 1

  set +u
  # shellcheck disable=SC1090
  source "$setup_script"
  echo ">>> 已 source ROS2: $label"
  return 0
}

lr_env_source_ros2_workspace() {
  local ws_path="${1:-}"
  local setup_script

  [[ -n "$ws_path" ]] || return 0

  ws_path="$(lr_env_expand_path "$ws_path")"
  setup_script="${ws_path}/install/setup.bash"

  if lr_env_safe_source_setup "$setup_script" "$setup_script"; then
    return 0
  fi
  echo ">>> WARN: 未找到 ROS2 setup.bash: $setup_script"
}

lr_env_try_source_ros2() {
  if [[ -n "${LR_ENV_ROS2_WORKSPACE:-}" ]]; then
    lr_env_source_ros2_workspace "$LR_ENV_ROS2_WORKSPACE"
    return 0
  fi
  local distro="${ROS_DISTRO:-jazzy}"
  local setup="/opt/ros/${distro}/setup.bash"
  if lr_env_safe_source_setup "$setup" "$setup"; then
    return 0
  fi
  echo ">>> WARN: 未配置 [ros2].workspace 且未找到 $setup；运行 ROS 节点前请 source ROS2。"
}

lr_env_uv_has_ros2_activate_hook() {
  [[ -f "$(lr_env_uv_venv_path)/bin/lr_ros2_workspace.sh" ]]
}

lr_env_uv_pip_install_editable() {
  local project_dir="$1"
  local pyproject="$project_dir/pyproject.toml"
  local deps=()
  local dep

  echo ">>> [uv] editable: $project_dir"
  uv pip install -e "$project_dir" --no-deps

  while IFS= read -r dep || [[ -n "$dep" ]]; do
    [[ -n "$dep" ]] && deps+=("$dep")
  done < <(lr_env_pyproject_pypi_deps "$pyproject")

  if [[ ${#deps[@]} -gt 0 ]]; then
    echo ">>> [uv] PyPI 依赖: ${deps[*]}"
    uv pip install "${deps[@]}"
  fi
}

lr_env_pip_install_editable() {
  local project_dir="$1"
  local pyproject="$project_dir/pyproject.toml"
  local deps=()
  local dep

  echo ">>> editable: $project_dir"
  python -m pip install -e "$project_dir" --no-deps

  while IFS= read -r dep || [[ -n "$dep" ]]; do
    [[ -n "$dep" ]] && deps+=("$dep")
  done < <(lr_env_pyproject_pypi_deps "$pyproject")

  if [[ ${#deps[@]} -gt 0 ]]; then
    echo ">>> PyPI 依赖: ${deps[*]}"
    python -m pip install "${deps[@]}"
  fi
}

# Shared bash snippet: register ros2-stack tab completion when the CLI is on PATH.
# Kept as a function so conda/uv activate hooks stay in sync.
lr_env_ros2_stack_completion_snippet() {
  local log_prefix="${1:-[env activate]}"
  cat <<EOF
# ros2-stack tab completion (same env that sources ROS2)
if [[ -n "\${BASH_VERSION:-}" ]] && command -v ros2-stack >/dev/null 2>&1; then
    # shellcheck disable=SC1090
    eval "\$(ros2-stack completion bash 2>/dev/null)" && \\
      echo "${log_prefix} Registered ros2-stack bash completion" || true
fi
EOF
}

# Shared snippet: hide fasim-activate while the env is active (avoids re-triggering
# or polluting fasim-<Tab> completion inside venv) and restore it on deactivate.
lr_env_hide_fasim_activate_snippet() {
  local mode="${1:-save_only}"
  cat <<'EOF'
# Hide fasim-activate while virtual env is active; restore on deactivate
if [[ -n "${ZSH_VERSION:-}" ]]; then
    if typeset -f fasim-activate >/dev/null 2>&1; then
        _LR_SAVED_FASIM_ACTIVATE="$(functions fasim-activate)"
        unset -f fasim-activate 2>/dev/null || true
    fi
elif [[ -n "${BASH_VERSION:-}" ]]; then
    if declare -F fasim-activate >/dev/null 2>&1; then
        _LR_SAVED_FASIM_ACTIVATE="$(declare -f fasim-activate)"
        unset -f fasim-activate 2>/dev/null || true
    fi
fi
EOF
  if [[ "$mode" == "wrap_deactivate" ]]; then
    cat <<'EOF'
if [[ -n "${_LR_SAVED_FASIM_ACTIVATE:-}" ]]; then
    if [[ -n "${ZSH_VERSION:-}" ]]; then
        if typeset -f deactivate >/dev/null 2>&1 && ! typeset -f _lr_orig_deactivate >/dev/null 2>&1; then
            eval "_lr_orig_deactivate () {${functions[deactivate]}}"
        fi
    elif [[ -n "${BASH_VERSION:-}" ]]; then
        if declare -F deactivate >/dev/null 2>&1 && ! declare -F _lr_orig_deactivate >/dev/null 2>&1; then
            eval "$(declare -f deactivate | sed '1s/^deactivate/_lr_orig_deactivate/')"
        fi
    fi
    if [[ -n "${ZSH_VERSION:-}" ]] && typeset -f _lr_orig_deactivate >/dev/null 2>&1 \
        || [[ -n "${BASH_VERSION:-}" ]] && declare -F _lr_orig_deactivate >/dev/null 2>&1; then
        deactivate() {
            local _lr_nondestructive=0
            [[ "${1-}" == "nondestructive" ]] && _lr_nondestructive=1
            _lr_orig_deactivate "$@"
            if [[ "$_lr_nondestructive" -eq 0 ]]; then
                if [[ -n "${_LR_SAVED_FASIM_ACTIVATE:-}" ]]; then
                    eval "$_LR_SAVED_FASIM_ACTIVATE"
                    unset _LR_SAVED_FASIM_ACTIVATE
                fi
                unset -f _lr_orig_deactivate 2>/dev/null || true
            fi
        }
    fi
fi
EOF
  fi
}

lr_env_write_conda_ros2_hook() {
  local env_prefix="$1"
  local ws_path="${2:-}"
  local fasim_root="${3:-${LR_ENV_FASIM_ISAAC_ROOT:-}}"
  local activate_dir deactivate_dir activate_script deactivate_script
  local isaac_expanded=""

  [[ -n "$env_prefix" && -d "$env_prefix" ]] || return 0

  activate_dir="${env_prefix}/etc/conda/activate.d"
  deactivate_dir="${env_prefix}/etc/conda/deactivate.d"
  activate_script="${activate_dir}/lr_ros2_workspace.sh"
  deactivate_script="${deactivate_dir}/lr_ros2_stack_completion.sh"
  mkdir -p "$activate_dir" "$deactivate_dir"

  : >"$activate_script"
  printf '#!/usr/bin/env bash\n' >>"$activate_script"
  if [[ -n "$ws_path" ]]; then
    ws_path="$(lr_env_expand_path "$ws_path")"
    cat >>"$activate_script" <<EOF
_LR_ROS2_WS=$(printf %q "$ws_path")
if [ -f "\${_LR_ROS2_WS}/install/setup.bash" ]; then
    set +u
    # shellcheck disable=SC1091
    source "\${_LR_ROS2_WS}/install/setup.bash"
    export MOTRIX_ROS2_SETUP="\${_LR_ROS2_WS}/install/setup.bash"
    echo "[conda activate] Sourced ROS2 workspace: \${_LR_ROS2_WS}/install/setup.bash"
else
    echo "[conda activate] WARN: ROS2 setup.bash not found at \${_LR_ROS2_WS}/install/setup.bash"
fi
EOF
  fi
  if [[ -n "$fasim_root" ]]; then
    isaac_expanded="$(lr_env_expand_path "$fasim_root")"
    cat >>"$activate_script" <<EOF
export FASIM_ISAAC_ROOT=$(printf %q "$isaac_expanded")
echo "[conda activate] FASIM_ISAAC_ROOT=\${FASIM_ISAAC_ROOT}"
EOF
  fi
  lr_env_ros2_stack_completion_snippet "[conda activate]" >>"$activate_script"
  lr_env_hide_fasim_activate_snippet "save_only" >>"$activate_script"
  chmod +x "$activate_script"

  cat >"$deactivate_script" <<'EOF'
#!/usr/bin/env bash
# Drop ros2-stack completion registered on activate (harmless if absent)
if [[ -n "${BASH_VERSION:-}" ]] && complete -p ros2-stack >/dev/null 2>&1; then
    complete -r ros2-stack 2>/dev/null || true
fi
# Restore fasim-activate when leaving conda env
if [[ -n "${_LR_SAVED_FASIM_ACTIVATE:-}" ]]; then
    eval "$_LR_SAVED_FASIM_ACTIVATE"
    unset _LR_SAVED_FASIM_ACTIVATE
fi
EOF
  chmod +x "$deactivate_script"

  echo ">>> conda activate.d: $activate_script"
  echo ">>> conda deactivate.d: $deactivate_script"
}

lr_env_write_uv_ros2_hook() {
  local venv_path="$1"
  local ws_path="${2:-}"
  local fasim_root="${3:-${LR_ENV_FASIM_ISAAC_ROOT:-}}"
  local hook_script activate_file isaac_expanded=""
  local marker_begin="# >>> lerobot_ros2 ros2 >>>"
  local marker_end="# <<< lerobot_ros2 ros2 <<<"

  [[ -f "${venv_path}/bin/activate" ]] || return 0

  hook_script="${venv_path}/bin/lr_ros2_workspace.sh"
  activate_file="${venv_path}/bin/activate"

  cat >"$hook_script" <<'EOF'
#!/usr/bin/env bash
# 由 ./init.sh ros2-workspace / fasim-isaac 生成，source .venv/bin/activate 时自动执行
EOF

  if [[ -n "$ws_path" ]]; then
    ws_path="$(lr_env_expand_path "$ws_path")"
    cat >>"$hook_script" <<EOF
_LR_ROS2_WS=$(printf %q "$ws_path")
if [[ -f "\${_LR_ROS2_WS}/install/setup.bash" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "\${_LR_ROS2_WS}/install/setup.bash"
    export MOTRIX_ROS2_SETUP="\${_LR_ROS2_WS}/install/setup.bash"
    echo "[venv activate] Sourced ROS2 workspace: \${_LR_ROS2_WS}/install/setup.bash"
elif [[ -f "/opt/ros/\${ROS_DISTRO:-jazzy}/setup.bash" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "/opt/ros/\${ROS_DISTRO:-jazzy}/setup.bash"
    echo "[venv activate] Sourced system ROS2: /opt/ros/\${ROS_DISTRO:-jazzy}"
else
    echo "[venv activate] WARN: 未找到 ROS2 setup.bash（工作空间或 /opt/ros）"
fi
EOF
  fi

  if [[ -n "$fasim_root" ]]; then
    isaac_expanded="$(lr_env_expand_path "$fasim_root")"
    cat >>"$hook_script" <<EOF
export FASIM_ISAAC_ROOT=$(printf %q "$isaac_expanded")
echo "[venv activate] FASIM_ISAAC_ROOT=\${FASIM_ISAAC_ROOT}"
EOF
  fi

  lr_env_ros2_stack_completion_snippet "[venv activate]" >>"$hook_script"
  lr_env_hide_fasim_activate_snippet "wrap_deactivate" >>"$hook_script"
  chmod +x "$hook_script"

  if grep -qF "$marker_begin" "$activate_file" 2>/dev/null; then
    awk -v begin="$marker_begin" -v end="$marker_end" '
      $0 == begin { skip=1; next }
      $0 == end { skip=0; next }
      !skip { print }
    ' "$activate_file" >"${activate_file}.tmp"
    mv "${activate_file}.tmp" "$activate_file"
  fi

  if [[ -n "$(tail -c 1 "$activate_file")" ]]; then
    printf '\n' >>"$activate_file"
  fi
  cat >>"$activate_file" <<EOF
$marker_begin
if [[ -n "\${VIRTUAL_ENV:-}" && -f "\${VIRTUAL_ENV}/bin/lr_ros2_workspace.sh" ]]; then
    # shellcheck disable=SC1091
    . "\${VIRTUAL_ENV}/bin/lr_ros2_workspace.sh"
fi
$marker_end
EOF

  echo ">>> venv activate 挂钩: $activate_file"
  echo ">>> ROS2/FaSim 钩子脚本: $hook_script"
}

lr_env_conda_env_prefix() {
  local env_name="${1:-$LR_ENV_CONDA_NAME}"
  if ! command -v conda >/dev/null 2>&1; then
    return 1
  fi
  conda env list | awk -v name="$env_name" '$1==name {print $(NF); found=1} END { exit !found }'
}

lr_env_apply_ros2_hooks() {
  local ws_path="${1:-}"
  local apply_all="${2:-0}"
  local fasim_root="${3:-}"
  local venv_path env_prefix
  local do_uv=0 do_conda=0

  lr_env_load_config "$(lr_env_root_dir)"
  [[ -n "$ws_path" ]] || ws_path="$LR_ENV_ROS2_WORKSPACE"
  [[ -n "$fasim_root" ]] || fasim_root="$LR_ENV_FASIM_ISAAC_ROOT"
  [[ -n "$ws_path" || -n "$fasim_root" ]] || return 0

  if [[ "$apply_all" == "1" ]]; then
    do_uv=1
    do_conda=1
  else
    case "$LR_ENV_BACKEND" in
      uv) do_uv=1 ;;
      conda) do_conda=1 ;;
    esac
  fi

  if [[ "$do_uv" -eq 1 ]]; then
    venv_path="$(lr_env_uv_venv_path)"
    if [[ -f "${venv_path}/bin/activate" ]]; then
      lr_env_write_uv_ros2_hook "$venv_path" "$ws_path" "$fasim_root"
    else
      echo ">>> WARN: 未找到 $venv_path，跳过 uv 挂钩（请先 ./init.sh env）"
    fi
  fi

  if [[ "$do_conda" -eq 1 ]]; then
    if env_prefix="$(lr_env_conda_env_prefix "$LR_ENV_CONDA_NAME")"; then
      lr_env_write_conda_ros2_hook "$env_prefix" "$ws_path" "$fasim_root"
    else
      echo ">>> WARN: conda 环境 '$LR_ENV_CONDA_NAME' 不存在，跳过 conda 挂钩（请先 ./init.sh env）"
    fi
  fi
}

lr_env_install_shell_alias() {
  local explicit_rc="${1:-}"
  local root venv_path conda_name backend
  local marker_begin="# >>> lerobot_ros2 fasim-activate >>>"
  local marker_end="# <<< lerobot_ros2 fasim-activate <<<"
  local legacy_begin="# >>> lerobot_ros2 fa-lerobot >>>"
  local legacy_end="# <<< lerobot_ros2 fa-lerobot <<<"
  local -a targets=()
  local rc_file tmp

  root="$(lr_env_root_dir)"
  lr_env_load_config "$root"
  backend="$LR_ENV_BACKEND"
  venv_path="$(lr_env_uv_venv_path)"
  conda_name="$LR_ENV_CONDA_NAME"

  if [[ -n "$explicit_rc" ]]; then
    targets=("$(lr_env_expand_path "$explicit_rc")")
  else
    targets=("${HOME}/.bashrc")
    if [[ -f "${HOME}/.zshrc" ]]; then
      targets+=("${HOME}/.zshrc")
    fi
  fi

  for rc_file in "${targets[@]}"; do
    mkdir -p "$(dirname "$rc_file")"
    [[ -f "$rc_file" ]] || : >"$rc_file"

    if grep -qF "$marker_begin" "$rc_file" 2>/dev/null || grep -qF "$legacy_begin" "$rc_file" 2>/dev/null; then
      tmp="$(mktemp)"
      awk -v begin="$marker_begin" -v end="$marker_end" \
          -v lbegin="$legacy_begin" -v lend="$legacy_end" '
        $0 == begin || $0 == lbegin { skip=1; next }
        $0 == end || $0 == lend { skip=0; next }
        !skip { print }
      ' "$rc_file" >"$tmp"
      mv "$tmp" "$rc_file"
    fi

    if [[ "$backend" == "conda" ]]; then
      cat >>"$rc_file" <<EOF

$marker_begin
if [[ "\${CONDA_DEFAULT_ENV:-}" != "${conda_name}" ]]; then
    fasim-activate() {
        if ! command -v conda >/dev/null 2>&1; then
            echo "[fasim-activate] 未检测到 conda" >&2
            return 1
        fi
        conda activate "${conda_name}"
    }
fi
$marker_end
EOF
    else
      cat >>"$rc_file" <<EOF

$marker_begin
if [[ "\${VIRTUAL_ENV:-}" != "${venv_path}" ]]; then
    fasim-activate() {
        local _lr_activate="${venv_path}/bin/activate"
        if [[ ! -f "\$_lr_activate" ]]; then
            echo "[fasim-activate] 未找到虚拟环境: \$_lr_activate（请先运行 ${root}/init.sh env）" >&2
            return 1
        fi
        # shellcheck disable=SC1090
        source "\$_lr_activate"
    }
fi
$marker_end
EOF
    fi

    echo ">>> 已写入 fasim-activate 激活函数: $rc_file (backend=$backend)"
  done

  if [[ "$backend" == "conda" ]]; then
    local env_prefix=""
    if env_prefix="$(lr_env_conda_env_prefix "$conda_name")"; then
      lr_env_write_conda_ros2_hook "$env_prefix" "$LR_ENV_ROS2_WORKSPACE" "$LR_ENV_FASIM_ISAAC_ROOT"
    fi
  elif [[ -f "${venv_path}/bin/activate" ]]; then
    lr_env_write_uv_ros2_hook "$venv_path" "$LR_ENV_ROS2_WORKSPACE" "$LR_ENV_FASIM_ISAAC_ROOT"
  fi
}

lr_env_activate_conda() {
  if ! command -v conda >/dev/null 2>&1; then
    echo "未检测到 conda，请先安装并配置 conda。"
    return 1
  fi

  if ! conda env list | awk '{print $1}' | grep -Fxq "$LR_ENV_CONDA_NAME"; then
    echo "conda 环境 '$LR_ENV_CONDA_NAME' 不存在，请先执行: ./init.sh env"
    return 1
  fi

  set +u
  eval "$(conda shell.bash hook)"
  conda activate "$LR_ENV_CONDA_NAME"
  return 0
}

lr_env_activate_uv() {
  local venv_path
  venv_path="$(lr_env_uv_venv_path)"

  if [[ ! -f "${venv_path}/bin/activate" ]]; then
    echo "uv 虚拟环境不存在: $venv_path"
    echo "请先执行: ./init.sh env"
    return 1
  fi

  set +u
  # shellcheck disable=SC1091
  source "${venv_path}/bin/activate"
  return 0
}

lr_env_activate() {
  local root="${1:-}"

  lr_env_load_config "$root"

  case "$LR_ENV_BACKEND" in
    conda)
      lr_env_activate_conda || return 1
      ;;
    uv)
      lr_env_activate_uv || return 1
      ;;
    *)
      echo "未知 backend: $LR_ENV_BACKEND（应为 conda 或 uv）"
      return 1
      ;;
  esac

  case "$LR_ENV_BACKEND" in
    uv)
      if ! lr_env_uv_has_ros2_activate_hook; then
        lr_env_try_source_ros2
      fi
      ;;
    conda)
      if [[ -n "$LR_ENV_ROS2_WORKSPACE" ]]; then
        lr_env_source_ros2_workspace "$LR_ENV_ROS2_WORKSPACE"
      fi
      ;;
  esac

  if [[ -n "${LR_ENV_FASIM_ISAAC_ROOT:-}" && -z "${FASIM_ISAAC_ROOT:-}" ]]; then
    export FASIM_ISAAC_ROOT
    FASIM_ISAAC_ROOT="$(lr_env_expand_path "$LR_ENV_FASIM_ISAAC_ROOT")"
  fi

  echo ">>> 已激活环境 (backend=$LR_ENV_BACKEND)"
  return 0
}

lr_env_install_editable() {
  local project_dir="$1"
  case "$LR_ENV_BACKEND" in
    uv)
      if ! command -v uv >/dev/null 2>&1; then
        echo "未检测到 uv，请先安装: https://docs.astral.sh/uv/"
        return 1
      fi
      echo ">>> [uv] rclpy / *-msgs / cv_bridge 由系统 ROS2 提供，不从 PyPI 解析"
      lr_env_uv_pip_install_editable "$project_dir"
      ;;
    conda|*)
      lr_env_pip_install_editable "$project_dir"
      ;;
  esac
}

lr_env_pip_install() {
  local pkg="$1"
  case "$LR_ENV_BACKEND" in
    uv) uv pip install "$pkg" ;;
    conda|*) python -m pip install "$pkg" ;;
  esac
}

lr_env_pip_install_torch() {
  local index_url="https://download.pytorch.org/whl/cu128"
  case "$LR_ENV_BACKEND" in
    uv)
      uv pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url "$index_url"
      ;;
    conda|*)
      python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url "$index_url"
      ;;
  esac
}
