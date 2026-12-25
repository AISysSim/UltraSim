# SPDX-FileCopyrightText: Copyright (c) 2026 UltraSim Team
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.builders import clos_dcqcn_config, custom_device_config
from ultrasim.engine.kernel import kernelgen

pytestmark = pytest.mark.cpu_only

_router_params = {"scheduler": "islip", "max_ports": 16}


def test_custom_module_params_become_arguments(tmp_path):
    config = custom_device_config(tmp_path, [{"type": "my_router", "params": _router_params}])
    missing, undeclared = {"scheduler": "islip"}, {**_router_params, "depth": 4}
    not_an_option = {**_router_params, "scheduler": "fifo"}
    not_an_integer = {**_router_params, "max_ports": "16"}

    assert kernelgen.node_types(config) == [
        ("DcqcnNic", "nic"),
        ("DcqcnNic", "nic"),
        ("MyRouter<mega::Islip, 16>", "switch"),
    ]
    for params in (missing, undeclared, not_an_option, not_an_integer):
        wrong = custom_device_config(tmp_path, [{"type": "my_router", "params": params}])
        with pytest.raises(ValueError):
            kernelgen.node_types(wrong)


def test_kernel_modules_follow_node_types():
    built_in = kernelgen.device_modules(kernelgen.node_types(clos_dcqcn_config()))
    custom_switch = kernelgen.device_modules([("DcqcnNic", "nic"), ("MyRouter<4>", "switch")])

    assert built_in == (["PfcEcnSwitch", "DcqcnNic"], ["switch", "nic"])
    assert custom_switch == (["MyRouter<4>", "DcqcnNic"], ["switch", "nic"])
    with pytest.raises(ValueError):
        kernelgen.device_modules([("TinyNic", "nic"), ("OtherNic", "nic")])
