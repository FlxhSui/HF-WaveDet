#!/usr/bin/env python
# coding: utf-8

# In[23]:


import json
import urllib
import urllib.request
import re
from pathlib import Path
import subprocess
import argparse


# In[6]:


def get_nic():
    nics = subprocess.check_output("ip -o -4 addr show | grep -E '10\.' | awk '{print $2}'", shell=True, text=True)
    nics = nics.strip().split('\n')

    for nic in nics:
        ips = subprocess.check_output("ip -4 addr show " + nic + " | grep inet | awk '{print $2}' | cut -d '/' -f 1", shell=True, text=True)
        ips = ips.strip().split('\n')
        macs = subprocess.check_output(f"cat /sys/class/net/{nic}/address | tr 'a-f' 'A-F' | tr -d ':'", shell=True, text=True)
        macs = macs.strip().split('\n')
    return ips[0], macs[0]


# In[24]:


class UserProfiles:
    def __init__(self, path='~/.config/cheng_login/login_config.json'):
        self._config_path = Path(path).expanduser()
        self.load(self._config_path)
        self._login_success = self._profiles.copy()
        self._login_info = {}
    
    def load(self, path=None):
        if path is None:
            path = self._config_path
        path = Path(path).expanduser()
        if not path.parent.exists():
            path.parent.mkdir()
        if not path.exists():
            self._profiles = {}
        else:
            with path.open(mode='r') as config_file:
                self._profiles = json.load(config_file)

    def save(self, path=None):
        if path == None:
            path = self._config_path
        path = Path(path).expanduser()
        
        with path.open(mode='w') as config_file:
            json.dump(self._login_success, config_file)

    def remove(self, user):
        self._login_success.pop(user)
        self._profiles.pop(user)

    def update(self, user, password):
        self._profiles.update({user: password})
    
    def login(self, user):
        inet_addr, mac = get_nic()
        if user not in self._profiles:
            raise KeyError(f"没有用户{user}")
        self._login_info[user] = (inet_addr, mac)
        user_account = user
        user_account = urllib.parse.quote(user_account, safe=":/?&=")
        password = self._profiles[user]
        password = urllib.parse.quote(password, safe=":/?&=")
        url = f"  "\
                f"user_account=,0,{user_account}&"\
                f"user_password={password}&"\
                f"wlan_user_ip={inet_addr}&"\
                "wlan_user_ipv6=&"\
                f"wlan_user_mac={mac}"\
                "wlan_ac_ip=$ac_ip&"\
                "wlan_ac_name=BRAS&"\
                "jsVersion=4.2&terminal_type=1&lang=en&lang=en&v=712"
        response = urllib.request.urlopen(url)
        response = response.read().decode('utf-8')
        json_match = re.search(r'dr1003\((.*)\);', response)
        if json_match is None:
            print("没有有效的json状态，原始输出如下")
            print(response)
            return
        json_response = json.loads(json_match.group(1))
        if json_response['msg'] == '校园网密码错误' and json_response['ret_code'] == 1 and json_response['result'] == 0:
            print('校园网密码错误')
            return False
        elif json_response['result'] == 1 and json_response['msg'] == 'Portal protocol authentication succeeded!':
            print('登录成功！')
            self._login_success.update({user_account: self._profiles[user_account]})
            return True
        elif json_response['result'] == 0 and json_response['ret_code'] == 2 and json_response['msg'] == f"IP: {inet_addr} 已经在线！":
            print(json_response['msg'])
            self._login_success.update({user_account: self._profiles[user_account]})
            return True
        else:
            print(f"未知状态，原始状态：{json_response}")
            return False
    def available_users(self):
        return list(self._login_success.keys())

    def has_user(self, user):
        return user in self._profiles

    def get_login_info(self, user):
        return self._login_info[user]        


# In[22]:


parser = argparse.ArgumentParser(description="校园网自动化登录脚本，不输入参数进入交互式登录")

parser.add_argument('-u', '--user', type=str, help="校园网账户，只给出此参数会从历史信息中登录，如果历史中没有会报错。配合-r选项会删除用户信息。")
parser.add_argument('-p', '--password', type=str, help="校园网账户密码")
parser.add_argument('-r', '--remove', action="store_true", help="移除账户和密码, 先使用-u规定用户，再使用此选项进行用户删除，-r比-p优先级高")

args = parser.parse_args()

profiles = UserProfiles()
if args.user is not None and args.remove:
    profiles.remove(args.user)
    profiles.save()
    print(f"用户{args.user}的信息已删除！")
elif args.user is not None and args.password is None:
    if profiles.has_user(args.user):
        profiles.login(args.user)
    else:
        print("没有此账户的历史登录记录")
elif args.user is not None and args.password is not None:
    profiles.update(args.user, args.password)
    loginState = profiles.login(args.user)
    if loginState:
        profiles.save()
elif args.user is None:
    user_list = profiles.available_users()
    while True:
        print("--------------------------")
        print("目前登录成功过的账号如下，您可以选择一个登录：")
        for idx, user in enumerate(user_list):
            print(f'{idx + 1}) {user}')
        print("--------------------------")
        while True:
            user_idx = input("输入您想选的序号：")
            try:
                user_idx = int(user_idx)
            except:
                print("请输入整数")
                continue
            if user_idx < 1 and user_idx > len(user_list):
                print("无效序号，请重新输入")
            else:
                break
        print("--------------------------")
        user_account = user_list[user_idx - 1]
        print(f"正在登录账号{user_account}")
        loginState = profiles.login(user_account)
        loginInfo = profiles.get_login_info(user_account)
        print(f"IP: {loginInfo[0]}")
        print(f"MAC: {loginInfo[1]}")
        print("--------------------------")
        if not loginState:
            while True:
                login_request = input("登录失败，是否重新登录？[Y/n] ")
                if login_request == "" or login_request == "Y" or login_request == "n" or login_request == "y" or login_request == "N":
                    break
            if login_request == "" or login_request == "Y" or login_request == "y":
                continue
            else:
                print("放弃登录")
                break
        else:
            print("登录成功！")
            profiles.save()
            break

