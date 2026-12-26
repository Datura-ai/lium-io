# Miner

**[Provider Documentation](https://docs.lium.io/providers)** — docs.lium.io calls a miner a *provider*, the
central miner the *self-hosted provider* ([setup guide](https://docs.lium.io/providers/self-hosted-provider)),
and an executor a *node*. Most providers do not run this service: the
[Lium.io Central Provider Server](https://docs.lium.io/providers/provider-configuration) runs it for them and is
ON by default in the [Provider Portal](https://provider.lium.io); nodes are set up with `lium mine`
([Node Quickstart](https://docs.lium.io/providers/nodes/quickstart)).

## Overview

This miner allows you to contribute your GPU resources to the Compute Subnet and earn compensation for providing computational power. You will run a central miner on a CPU server, which manages multiple executors running on GPU-equipped machines.

### Central Miner Server Requirements

To run the central miner, you only need a CPU server with the following specifications:

- **CPU**: 4 cores
- **RAM**: 8GB
- **Storage**: 50GB available disk space
- **OS**: Ubuntu (recommended)

### Executors

Executors are GPU-equipped machines that perform the computational tasks. The central miner manages these executors, which can be easily added or removed from the network.

To see the compatible GPUs to mine with and their relative rewards, see this dict [here](https://github.com/Datura-ai/lium-io/blob/main/neurons/validators/src/services/const.py).

## Installation

### Using Docker

#### Step 1: Clone the Git Repository

```
git clone https://github.com/Datura-ai/lium-io.git
```

#### Step 2: Install Required Tools

```
cd lium-io && chmod +x scripts/install_miner_on_ubuntu.sh && ./scripts/install_miner_on_ubuntu.sh
```

Verify if bittensor and docker installed: 
```
btcli --version
```

```
docker --version
```

If one of them isn't installed properly, install using following link:     
For bittensor, use [This Link](https://github.com/opentensor/bittensor/blob/master/README.md#install-bittensor-sdk) \
For docker, use [This Link](https://docs.docker.com/engine/install/)

#### Step 3: Setup ENV
```
cp neurons/miners/.env.template neurons/miners/.env
```

Fill in your information for:

`BITTENSOR_WALLET_NAME`: Your wallet name for Bittensor. You can check this with `btcli wallet list`

`BITTENSOR_WALLET_HOTKEY_NAME`: The hotkey name of your wallet's registered hotkey. If it is not registered, run `btcli subnet register --netuid 51`. 

`EXTERNAL_IP_ADDRESS`: The external IP address of your central miner server. Make sure it is open to external connections on the `EXTERNAL PORT`

`RENTAL_REQUEST_HOOK`: (Optional) The URL for the call hook. Miners will terminate chute programs within seconds using this hook.

`HOST_WALLET_DIR`: The directory path of your wallet on the machine.

`INTERNAL_PORT` and `EXTERNAL_PORT`: Optionally customize these ports. Make sure the `EXTERNAL PORT` is open for external connections to connect to the validators.

`COMPUTE_REST_API_URL`: The Lium backend the miner talks to (template default `https://lium.io/api`).


#### Step 4: Start the Miner

```
cd neurons/miners && docker compose up -d
```

#### Updates

The miner updates itself. The stack runs `miner-runner` and `watchtower`. Every 60 seconds `watchtower` checks for a new runner image and recreates the runner, and the runner pulls the current miner image and recreates the miner. A stack started from an older compose file may still run `containrrr/watchtower`, which stops on Docker Engine 29 and later; the runner replaces it with the `nickfedor/watchtower` release that `docker-compose.yml` pins by digest when it starts.

If the standard stack is behind, run this once in the checkout:

```
cd neurons/miners && git pull && docker compose pull && docker compose up -d
```

A miner run from source or from your own compose file (also `docker-compose.app.yml` started by hand) does not update itself. Do not run the command above there: it starts a second stack next to yours. For a run from source, pull the code and restart the miner and the connector. For your own compose file, `docker compose ls` shows the project name and the file. Update only the miner and the connector, with your own names:

```
docker compose -p <project> -f <compose file> pull miner connector
docker compose -p <project> -f <compose file> up -d --no-deps miner connector
```

## Managing Ethereum Address

### Associating Your Ethereum Address into Subnet

Before managing executors, you need to associate your Ethereum address with your Bittensor hotkey. This is a one-time setup requirement. Use the following command:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py associate-eth --private-key <ethereum-private-key>
```

- `<ethereum-private-key>`: Your Ethereum private key that will be associated with your Bittensor hotkey.

### Get the associated Ethereum Address

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py get-associated-evm-address
```

### Transfer TAO to Ethereum Address from your Miner Wallet

Reclaim transactions (see [Withdrawing Collateral](#withdrawing-collateral)) pay gas from your Ethereum Address, so it needs a small TAO balance first.

To transfer TAO from your miner wallet (the wallet in your env config), you can use the following command 

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py transfer-tao-to-eth-address --amount <tao-amount> --private-key <ethereum-private-key>
```
- `<tao-amount>`: TAO amount you are going to transfer.
- `<ethereum-private-key>`: Your Ethereum private key that is used for association.

You will be prompted to enter your Bittensor wallet password to proceed the transfer.

### Convert Ethereum Address to SS58 format
You can transfer TAO to the Ethereum Address manually with btcli.

To do so, you need to have SS58 format address of your Ethereum Address.

You can transfer TAO to this address from any wallet.

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py get-eth-ss58-address --private-key <ethereum-private-key>
```

- `<ethereum-private-key>`: Your Ethereum private key that is used for association.

### Get Balance of Ethereum Address
```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py get-balance-of-eth-address --private-key <ethereum-private-key>
```

- `<ethereum-private-key>`: Your Ethereum private key that is used for association.


## Managing Executors

### What is a Validator Hotkey?

The **validator hotkey** is a unique identifier tied to a validator that authenticates and verifies the performance of your executor machines. When you specify a validator hotkey during executor registration, it ensures that your executor is validated by this specific validator.

### Adding an Executor

Executors are machines running on GPUs that you can add to your central miner. The more executors (GPUs) you have, the greater your compensation will be. Here's how to add them:

1. Ensure the executor machine is set up and running Docker. For more information, follow the [executor README.md here](../executor/README.md)
2. Use the following command to add an executor to the central miner:

    ```bash
    docker exec -it <container-id or name> pdm run /root/app/src/cli.py add-executor --address <executor-ip-address> --port <executor-port> --price <gpu-price> [--validator <validator-hotkey>]
    ```

    **Required parameters:**
    - `<executor-ip-address>`: The IP address of the executor machine.
    - `<executor-port>`: The port number used for the executor (default: `8001`).
    - `<gpu-price>`: GPU price per hour in USD for the executor.

    **Optional parameters:**
    - `<validator-hotkey>`: The validator hotkey that you want to give access to this executor. If not provided, the validator this miner trusts (see [Which validator the miner trusts](#which-validator-the-miner-trusts)) is used.

    **Tier:** a node added with this command starts on the **Spot** tier; the command has no tier option. A node you deleted in the Provider Portal and add again at the same IP and port within 7 days keeps its earlier tier. To move it to **Secure**, open the node's page in the Provider Portal and click **Change Tier**; a node can change tier once every 24 hours.

### List Executors

To list added executors from the central miner, follow these steps:

1. run following command:

    ```bash
    docker exec -it <docker instance> pdm run /root/app/src/cli.py show-executors
    ```

### Switch validator

To switch validator you can use the following command

```bash
docker exec -it <docker instance> pdm run /root/app/src/cli.py switch-validator --address <executor-ip-address> --port <executor-port> --validator <validator-hotkey>
```

- `<executor-ip-address>`: The IP address of the executor machine.
- `<executor-port>`: The port number used for the executor.
- `<validator-hotkey>`: The validator hotkey you want to switch

### Set/Update Executor GPU Price

Run the following command to set or update the executor price:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py update-executor-price --address <executor-ip-address> --port <executor-port> --price <gpu-price>
```

- `<executor-ip-address>`: The IP address of the executor machine.
- `<executor-port>`: The port number used for the executor.
- `<gpu-price>`: GPU price per hour in USD for the executor.

### Removing an Executor

To remove an executor from the central miner, follow these steps:
1. Run the following command to remove the executor:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py remove-executor --address <executor-ip-address> --port <executor-port>
```

- `<executor-ip-address>`: The IP address of the executor machine.
- `<executor-port>`: The port number used for the executor.

2. Type "y" and click enter in the interactive shell.

An executor that still holds collateral on the contract stays registered until its collateral is withdrawn (see below).

## Withdrawing Collateral

Executors run and earn without collateral. If an executor still holds a TAO deposit from earlier, withdraw it in two steps: start a reclaim request, then finalize it once the request's deny window has passed. Both steps are transactions from the Ethereum Address associated with your hotkey.

Deposits sit on one of two collateral contracts: version `1.0.2` (current) or `1.0.0` (deposits made before 1.0.2). `reclaim-collateral` and `finalize-reclaim-request` find the contract that holds the executor's collateral or your reclaim request. `reclaim-collateral`, `finalize-reclaim-request` and the three read commands (`get-miner-collateral`, `get-executor-collateral`, `get-reclaim-requests`) also take `--contract <version>` to pick one directly; the read commands ask for the version when it is left out.

### Getting Miner Collateral

To check the collateral of the registered executors on one contract version, use the following command:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py get-miner-collateral
```

This will display the TAO collateral of the executors registered in this miner's database, on the selected contract version only. Run it once per version to see both.

### Getting Executor Collateral

To check the collateral amount for a specific executor, use the following command:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py get-executor-collateral --address <executor-ip-address> --port <executor-port>
```

- `<executor-ip-address>`: The IP address of the executor machine.
- `<executor-port>`: The port number used for the executor.

This will display the TAO collateral associated with the specified executor.

### Reclaim Request

To reclaim your collateral, use the following command:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py reclaim-collateral --executor_uuid <executor_uuid>
```

- `<executor_uuid>`: The uuid of the executor.
- The command asks for the Ethereum private key at a hidden prompt, so the key stays out of shell history and the process list.

The command logs the reclaim request ID; keep it for the finalize step.

If the answer to a reclaim or finalize is lost, run the same command again. It first reads the outcome of the earlier transaction, which is kept in `~/.bittensor/wallets/.lium-collateral-sent.json` (`COLLATERAL_SENT_RECORD`), and sends nothing new until that outcome is known. A mined reclaim is reported with its reclaim request ID. After that, a finalize that was mined shows up as "no open reclaim request". Any error answer to a send keeps that record, since a gateway can pass the transaction on and still answer with an error. If the RPC does not serve the earlier transaction's receipt or its block, run the command again with `SUBTENSOR_EVM_RPC_URL` set to an RPC that does, or look the transaction up on the explorer and, once you know its outcome, delete the file. If the earlier transaction is still not mined after it is broadcast again, do not delete the file: no receipt on one RPC does not prove it can never be mined. Run `docker exec -it <container-id or name> pdm run /root/app/src/cli.py replace-collateral-transaction` instead; it asks for the Ethereum private key at a hidden prompt and takes no `--private-key` option. It signs the same call again at the same nonce with a gas price at least 12.5% higher (and never above `COLLATERAL_MAX_GAS_PRICE_GWEI`), adds it to the file before it broadcasts it, and waits for a receipt of either transaction. Only one of them can be mined, and no other nonce is signed until one of them has a receipt. Then run the reclaim or finalize again if it still needs doing.

### Getting Miner Reclaim Requests

To view open reclaim requests, use the following command:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py get-reclaim-requests
```

This prints the open reclaim requests started in the last ~1000 blocks (about 3 hours) for executors in this miner's database. The default finney RPC keeps only about the last 256 blocks (about 50 minutes); with it, the command warns that older requests are not listed. Their IDs are in the output of the reclaim command that started them, or set `SUBTENSOR_EVM_RPC_URL` to an RPC that keeps older blocks.

### Contract versions

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py show-contract-versions
docker exec -it <container-id or name> pdm run /root/app/src/cli.py current-contract-version
```

`show-contract-versions` lists the collateral contract versions with their addresses; `current-contract-version` prints the one this miner uses.

### Which validator the miner trusts

The miner accepts sign-in from the validator named in a message the SN51 subnet owner signed (`lium-validator:<validator hotkey>:<revision>`, checked against the owner coldkey read from chain), the same message the executor follows. It ships with the image (`src/validator_trust_message.json`) and is refreshed every few minutes from `<COMPUTE_REST_API_URL>/watchtower/validator-message`; a higher revision replaces the held one, and on any error the miner keeps the last good message. Every message taken is stored in the miner database, so a restart keeps the same validator with the backend and the chain unreachable. No setting or `.env` entry changes it. The validator and revision in use are logged at start (`Validator trust at start`) and on every change (`Validator trust: now trusting`).

After a validator change, executor rows keyed to a validator this miner trusted before are served to the new one; no row migration is needed. `migrate-validator-hotkey` re-keys rows by hand if you want to: `--from-hotkey` names the hotkey the rows are keyed to, `--to-hotkey` defaults to the trusted validator, and `--dry-run` prints the row count without changing anything.

```shell
docker exec -it <container-id or name> pdm run /root/app/src/cli.py migrate-validator-hotkey --from-hotkey <old-hotkey> --dry-run
docker exec -it <container-id or name> pdm run /root/app/src/cli.py migrate-validator-hotkey --from-hotkey <old-hotkey>
```

### Finalizing a Reclaim Request

To finalize a reclaim request and reclaim your collateral, use the following command:

```bash
docker exec -it <container-id or name> pdm run /root/app/src/cli.py finalize-reclaim-request --reclaim-request-id <reclaim-request-id>
```

- `<reclaim-request-id>`: The ID of the reclaim request you wish to finalize.
- The command asks for the Ethereum private key at a hidden prompt, so the key stays out of shell history and the process list.

This command will finalize the reclaim request and return the collateral to your account. Reclaim request IDs are counted per contract; when the same ID is open on both contracts for your key, the command asks for the version.

### Monitoring earnings

To monitor your earnings, use [Taomarketcap.com](https://taomarketcap.com/subnets/51/miners)'s subnet 51 miner page to track your daily rewards, and relative performance with other miners.
