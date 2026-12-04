#!/bin/bash

# DSE Framework Manual Mode Shell Wrapper
# Usage: ./run_manual.sh <command> [options]

# Check if environment is set up (user should source env.sh manually)
if [ -z "$SYSTEMC_HOME" ]; then
    echo -e "\033[1;33m⚠️  Environment not set up\033[0m"
    echo ""
    echo "Please set up your environment first:"
    echo "  source ~/.dse_framework/env.sh"
    echo ""
    echo "Or add to your ~/.bashrc for automatic setup:"
    echo "  echo 'source ~/.dse_framework/env.sh' >> ~/.bashrc"
    echo ""
    exit 1
fi

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print usage
print_usage() {
    echo -e "${GREEN}DSE Framework Manual Mode${NC}"
    echo "Step-by-step execution with workspace management"
    echo ""
    echo -e "${YELLOW}Usage:${NC}"
    echo "  $0 setup --model <model> --hardware <hardware> --workspace <name> [options]"
    echo "  $0 status [--workspace <name>]"
    echo "  $0 list"
    echo "  $0 clean --workspace <name> [--from-stage <stage>]"
    echo "  $0 delete --workspace <name> --confirm"
    echo ""
    echo -e "${YELLOW}Stage Commands:${NC}"
    echo "  all             Run complete pipeline: setup → filter_graph → layer_grouping → simulation"
    echo "  setup           Stage 1: Initialize workspace and generate graph"
    echo "  filter_graph    Stage 2: Apply graph filtering/simplification"
    echo "  layer_grouping  Stage 3: Group layers into subgraphs"
    echo "  simulation      Stage 4: Generate schedules and run TLM simulation (fast mode by default)"
    echo ""
    echo -e "${YELLOW}Workspace Commands:${NC}"
    echo "  status          Show workspace status and progress"
    echo "  list            List all available workspaces"
    echo "  clean           Clean workspace data"
    echo "  delete          Delete workspace (requires --confirm)"
    echo ""
    echo -e "${YELLOW}Common Options:${NC}"
    echo "  --workspace <name>      Workspace name (looks in workspaces/manual/)"
    echo "  --workspace-path <path> Direct path to workspace (for DSE or custom locations)"
    echo "  --overwrite             Overwrite existing workspace when creating new one"
    echo "  --scheduler-mode fast|full  Scheduler mode for simulation (default: fast)"
    echo "  --gen-lid-pass-info     (simulation/all) Also write pass_info_lid.json (off by default)"
    echo "  --empty c|t|a           (layer_grouping) Set router_ids to [-1] in LP-SM.json:"
    echo "                            c = compute nodes only, t = tensor nodes only, a = all nodes"
    echo ""
    echo -e "${YELLOW}Initial LP-SM Options (all/layer_grouping):${NC}"
    echo "  --init-lp-sm random     (default) Random partition_dims and core/DRAM placement from --seed"
    echo "  --init-lp-sm reference  LP-SM of the NetTLMSim manual example (fixed; --seed ignored)"
    echo "  --seed <N>              Seed for random. Without it a new seed is drawn each run;"
    echo "                          it is saved in LP-SM.json (_meta.seed) and printed after layer_grouping."
    echo "                          The same seed gives the same LP-SM.json and results on every machine."
    echo ""
    echo -e "${YELLOW}Examples:${NC}"
    echo "  # Run complete pipeline automatically (recommended; random initial LP-SM)"
    echo "  $0 all --model bert-block --hardware 36core_12dram --workspace my_auto_test"
    echo ""
    echo "  # Reproduce the manual's example LP-SM"
    echo "  $0 all --model bert-block --hardware 36core_12dram --workspace example --init-lp-sm reference"
    echo ""
    echo "  # Reproduce a random LP-SM from its seed"
    echo "  $0 all --model bert-block --hardware 36core_12dram --workspace test_seed99 --seed 99"
    echo ""
    echo "  # Create new workspace and run setup manually"
    echo "  $0 setup --model bert-block --hardware 36core_12dram --workspace my_experiment"
    echo ""
    echo "  # Check progress"
    echo "  $0 status --workspace my_experiment"
    echo ""
    echo "  # List all workspaces"
    echo "  $0 list"
    echo ""
    echo "  # Clean workspace from specific stage"
    echo "  $0 clean --workspace my_experiment --from-stage filter_graph"
    echo ""
    echo "  # Run simulation on DSE workspace using direct path"
    echo "  $0 simulation --workspace-path workspaces/dse/exp_36pe_random/dse_run_001/candidates/candidate_001"
    echo ""
    echo -e "${YELLOW}Available Models:${NC}"
    if [ -d "presets/models" ]; then
        for model_file in presets/models/*.json; do
            if [ -f "$model_file" ]; then
                model_name=$(basename "$model_file" .json)
                # Extract description from JSON if available
                description=$(grep -m1 '"description"' "$model_file" 2>/dev/null | sed 's/.*"description"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/' || echo "Neural network model")
                printf "  %-20s %s\n" "$model_name" "$description"
            fi
        done
    else
        echo "  bert-block      BERT transformer block"
    fi
    echo ""
    echo -e "${YELLOW}Available Hardware:${NC}"
    if [ -d "presets/hardware" ]; then
        for hw_file in presets/hardware/*.json; do
            if [ -f "$hw_file" ]; then
                hw_name=$(basename "$hw_file" .json)
                # Extract Core and DRAM counts from filename
                pe_count=$(echo "$hw_name" | sed 's/\([0-9]*\)pe.*/\1/')
                dram_count=$(echo "$hw_name" | sed 's/.*_\([0-9]*\)dram.*/\1/')
                printf "  %-20s %s Cores with %s DRAM units\n" "$hw_name" "$pe_count" "$dram_count"
            fi
        done
    else
        echo "  16core_4dram      16 Cores with 4 DRAM units"
        echo "  32core_8dram      32 Cores with 8 DRAM units"
        echo "  36core_12dram     36 Cores with 12 DRAM units"
    fi
}

# Function to check if Python entry point exists
check_python_entry() {
    if [ ! -f "scripts/run_manual.py" ]; then
        echo -e "${RED}Error: scripts/run_manual.py not found${NC}"
        echo "Make sure you're running this script from the DSE framework root directory"
        exit 1
    fi
}

# Function to run Python entry point with error handling
run_python_command() {
    check_python_entry

    echo -e "${BLUE}Running:${NC} python3 scripts/run_manual.py $*"
    echo ""

    # Check if Python is available
    if ! command -v python3 &> /dev/null; then
        echo -e "${RED}❌ Error: python3 not found${NC}"
        echo "Please install Python 3 or run: ./setup_env.sh"
        exit 1
    fi

    # Check if required Python packages are available
    if ! python3 -c "import pydantic" &> /dev/null; then
        echo -e "${RED}❌ Error: Required Python packages not installed${NC}"
        echo "Please run: ./setup_env.sh"
        exit 1
    fi

    python3 scripts/run_manual.py "$@"
    EXIT_CODE=$?

    echo ""
    if [ $EXIT_CODE -eq 0 ]; then
        echo -e "${GREEN}Command completed successfully${NC}"
    else
        echo -e "${RED}❌ Command failed with exit code $EXIT_CODE${NC}"
        echo ""
        echo "Common solutions:"
        echo "  1. Check command syntax: ./run_manual.sh --help"
        echo "  2. Verify workspace exists: ls workspaces/manual/"
        echo "  3. Check previous stages completed successfully"
        echo "  4. Re-run setup if needed: ./setup_env.sh"
        echo ""
    fi

    return $EXIT_CODE
}

# Main script logic
if [ $# -eq 0 ]; then
    print_usage
    exit 1
fi

COMMAND="$1"
shift

case "$COMMAND" in
    all|setup|filter_graph|layer_grouping|mapping|simulation)
        run_python_command "$COMMAND" "$@"
        ;;
    status|list|clean|delete)
        run_python_command "$COMMAND" "$@"
        ;;
    help|--help|-h)
        print_usage
        exit 0
        ;;
    *)
        echo -e "${RED}Error: Unknown command '$COMMAND'${NC}"
        echo ""
        print_usage
        exit 1
        ;;
esac
