import glob, json, os, re, string, subprocess, sys, tarfile, time, urllib.request
from collections import Counter
from pathlib import Path

for pkg in ("bitsandbytes", "accelerate", "transformers", "peft"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

assert torch.cuda.is_available(), "CUDA GPU is required"
print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

RUN_LABEL = "exp002_verispan_qwen3_4b"
BASE_MODEL = "Qwen/Qwen3-4B-Base"
SQUAD_EVAL_IDS = set(['571cd703dd7acb1400e4c184', '5ad4da795b96ef001a10a3ea', '5ad3f350604f3c001a3ff8f0', '5725d16aec44d21400f3d61e', '5a0c6d26f5590b0018dab40d', '5a668b33f038b7001ab0bf91', '57373a9fc3c5551400e51e7c', '56e1dc62cd28a01900c67bcc', '5a1c8753b4fb5d001871466b', '57265e97708984140094c3c7', '57115b2850c2381900b54a82', '5726a3c6f1498d1400e8e5af', '572985011d04691400779505', '572753335951b619008f8854', '572677e7708984140094c726', '5a3e40d1378766001a00251f', '5730042804bcaa1900d77011', '5a89128d3b2508001a72a497', '571a4b0f10f8ca1400304fd6', '5ad26586d7d075001a4291b5', '5ad4cd245b96ef001a10a110', '5ad04ecf77cf76001a686fb0', '5730040f947a6a140053cf50', '570d391fb3d812140066d578', '5acfef5477cf76001a686582', '5a668d4ef038b7001ab0bfc2', '572a04d51d046914007796cf', '5ad3ee11604f3c001a3ff7d9', '5a2ecd6da83784001a7d24a9', '57308f6b8ab72b1400f9c584', '5a8241e631013a001a335364', '5a8913713b2508001a72a49f', '5ad4f4d95b96ef001a10a793', '572755b7708984140094dc4e', '5a1c836ab4fb5d0018714638', '5ad4f3a25b96ef001a10a75a', '5a7b05cd21c2de001afe9cd9', '572a03086aef0514001551a4', '5a7b44ae21c2de001afe9e24', '572a1fe16aef0514001552d0', '5a57f487770dc0001aeefefc', '5ad3f5b0604f3c001a3ff9ad', '57335c20d058e614000b58fa', '5a6ce4164eec6b001a80a681', '571c9348dd7acb1400e4c118', '572659535951b619008f7040', '5a668d25f038b7001ab0bfad', '5737a9afc3c5551400e51f64', '571cb27fdd7acb1400e4c135', '5728f50baf94a219006a9e58', '5727cebc2ca10214002d96f3', '5733ea04d058e614000b6598', '5ad3c75a604f3c001a3ff047', '5ad4a682ba00c4001a268ecc', '572945b11d04691400779232', '5acfe5ce77cf76001a6863af', '5a0c9832f5590b0018dab492', '5ad02ef677cf76001a686d68', '5727d6faff5b5019007d969b', '571cca4add7acb1400e4c154', '5ad10ece645df0001a2d0b9a', '5ad2b5ddd7d075001a429ff3', '573383d0d058e614000b5c36', '5a7b070121c2de001afe9ced', '5705e4fe75f01819005e7705', '5ad29b43d7d075001a429bcd', '5a25b668ef59cd001a623c79', '5a839654e60761001a2eb7f2', '5a2eb95ca83784001a7d2429', '5a822dc931013a001a335299', '5ad2b5ddd7d075001a429ff2', '5ad3a16d604f3c001a3fe9e5', '5730b7ce069b5314008322c3', '572fdd03a23a5019007fcaa1', '5ad4003b604f3c001a3ffcb9', '572fffb1b2c2fd14005686f9', '5acfe91c77cf76001a68643a', '5ad400b0604f3c001a3ffce0', '5acf7fdf77cf76001a684fd4', '5ad567055b96ef001a10adee', '5a6ce2ec4eec6b001a80a677', '572a1fe16aef0514001552d1', '5729f69caf94a219006aa6fb', '5737a7351c456719005744f3', '57282dfb4b864d190016466a', '5733f1784776f41900661577', '5727fc37ff5b5019007d9a18', '5ad243a7d7d075001a428a06', '5a55114d134fea001a0e18c6', '5ad27294d7d075001a42949d', '572fc5a1947a6a140053cc8a', '5ad14012645df0001a2d13b2', '5a551a65134fea001a0e191d', '571112ada58dae1900cd6bcc', '5a6cef5a4eec6b001a80a6fc', '5a1c60f0b4fb5d0018714612', '5ad0511577cf76001a686fcb', '5ad4df065b96ef001a10a4f8', '5705fd8475f01819005e7843', '572a0bfaaf94a219006aa77c', '5a82370631013a001a3352e4', '5ad2a3b3d7d075001a429d5e', '56e1a38de3433e140042305f', '5a6cbba74eec6b001a80a656', '5ad03b7977cf76001a686eae', '5a8944653b2508001a72a57a', '5a668c1af038b7001ab0bfa5', '5ad54c2f5b96ef001a10ac5d', '572a0f073f37b3190047867f', '5a7b3dd921c2de001afe9dfa', '57264586f1498d1400e8dac6', '5705f7c875f01819005e77e0', '5ad0440877cf76001a686f41', '5a668b1df038b7001ab0bf8a', '5726542ff1498d1400e8dc29', '5729fd56af94a219006aa731', '5ad139b2645df0001a2d1296', '5a6381d868151a001a922322', '57113be3a58dae1900cd6d29', '5acfa18177cf76001a6855fb', '5acff55577cf76001a686620', '5ad4f5765b96ef001a10a7a6', '5ad15289645df0001a2d175b', '5727d9c43acd2414000dee18', '5726a1e5dd62a815002e8b86', '572ff935b2c2fd140056869d', '571cc6f85efbb31900334de6', '5a6792f1f038b7001ab0c2ee', '5a6ce9ab4eec6b001a80a6c3', '571c8198dd7acb1400e4c0d2', '57286192ff5b5019007da1df', '57299c2c6aef051400155022', '5ad28a57d7d075001a4299b0', '5a6ced7d4eec6b001a80a6e3', '5a2c3a5cbfd06b001a5aea7d', '56e1ddfce3433e14004231d6', '5729a3716aef05140015506d', '57284456ff5b5019007da05c', '572fd1c4947a6a140053cd05', '572ffc0f947a6a140053cef0', '5ad139b2645df0001a2d1293', '5a6ce4fa4eec6b001a80a688', '572864542ca10214002da2e2', '570953a7efce8f15003a7e00', '5ad500e95b96ef001a10a916', '5733db8dd058e614000b6428', '5728128cff5b5019007d9c76', '5729d36b1d0469140077960b', '5726a3c6f1498d1400e8e5b2', '5728fd3c3f37b31900477f2d', '57299021af94a219006aa50b', '5706143575f01819005e7951', '5ad28861d7d075001a42993e', '572a005f1d046914007796bb', '5727da564b864d1900163e8f', '57060eaf75f01819005e7913', '56e1b754cd28a01900c67abe', '573750f61c45671900574469', '5a550e6f134fea001a0e1880', '572fc80b04bcaa1900d76d12', '56e1a38de3433e1400423060', '5ad26aa8d7d075001a429323', '5a3e3614378766001a0024ed', '57264cac708984140094c1b7', '5729f24baf94a219006aa6de', '5a57f487770dc0001aeeff00', '573784fa1c45671900574483', '5ad3ad01604f3c001a3febd5', '57299021af94a219006aa50c', '56e1dc62cd28a01900c67bce', '5ad25963d7d075001a428e0d', '5a664612c2b11c001a425f0d', '572a1dbb3f37b319004786f7', '5ad4a75aba00c4001a268ee9', '572812e74b864d19001643ce', '5ad292f0d7d075001a429ad6', '5710ed7bb654c5140001fa2b', '5a5918ff3e1742001a15cf82', '57299ec43f37b3190047850d', '572643de5951261400b5195a', '5ad273b5d7d075001a4294b9', '5727db85ff5b5019007d96fc', '5ad405f0604f3c001a3ffe30', '5ad414dd604f3c001a4002c7', '5ad25e17d7d075001a428f14', '5acfa93777cf76001a685780', '570d2c20fed7b91900d45ca8', '5ad03efa77cf76001a686ede', '572982e66aef051400154f95', '5acfec2077cf76001a6864f6', '5ad568175b96ef001a10ae12', '57094d489928a8140047150d', '5a63981168151a001a9223b4', '57060eaf75f01819005e7911', '5729727baf94a219006aa43a', '5ad4081b604f3c001a3ffeda', '572fcd86947a6a140053ccda', '5a678f35f038b7001ab0c2c7', '5726f96ddd62a815002e969c', '5a38c16aa4b263001a8c1902', '5ad266f6d7d075001a4291ff', '57274ca8dd62a815002e9aa8', '5a38d2f9a4b263001a8c193d', '5729a26d6aef05140015505d', '572810ec2ca10214002d9d08', '5729fb003f37b31900478629', '5ad4d6a75b96ef001a10a2c8', '5a25a709ef59cd001a623c11', '5a892d303b2508001a72a4f1', '5ad40397604f3c001a3ffd85', '5a2c16e3bfd06b001a5ae9e9', '5a82001531013a001a3350a2', '572812e74b864d19001643d1', '5ad40cac604f3c001a400089', '5729f5a03f37b31900478606', '57287fec4b864d1900164a3d', '5728ed94ff5b5019007da97c', '5a75054b97ca42001a521dcd', '572649d8f1498d1400e8db3a', '5728d7c54b864d1900164f4e', '5ad26235d7d075001a429082', '571cca4add7acb1400e4c151', '572657d9dd62a815002e8232', '5ad4e4425b96ef001a10a575', '5a8929e43b2508001a72a4dc', '57115ff82419e314009555c5', '5730042804bcaa1900d77013', '572a09abaf94a219006aa75f', '5a592f3f3e1742001a15cffe', '5730a40f396df91900096235', '5729a03f1d04691400779596', '57284618ff5b5019007da0aa', '5a2ebb5fa83784001a7d2449', '5728710c3acd2414000df9f1', '5726545f708984140094c2a6', '5728128cff5b5019007d9c7a', '5737a7351c456719005744f5', '572a0e0e1d0469140077970a', '5729e2b76aef0514001550d1', '5ad264e2d7d075001a42917d', '5ad3c46a604f3c001a3fefb3', '5a67d87ef038b7001ab0c48d', '573007fab2c2fd140056876c', '572825a92ca10214002d9f00', '5ad28614d7d075001a4298c2', '57299a6f6aef051400155018', '5ad56ef05b96ef001a10aea8', '5ad3c1ad604f3c001a3fef8d', '571cc8815efbb31900334def', '56e19724cd28a01900c679fa', '573403394776f419006616df', '572a135daf94a219006aa79f', '5ad21e1ad7d075001a42846f', '5a668d4ef038b7001ab0bfc4', '5ad2b5ddd7d075001a429ff5', '571099b2b654c5140001f9b4', '5a63866968151a001a922337', '5ad419f8604f3c001a40049d', '5a8241e631013a001a335362', '570602fa52bb89140068979f', '5a7b064b21c2de001afe9ce4', '57114667a58dae1900cd6d81', '5a66a156f038b7001ab0c074', '5a25b668ef59cd001a623c7a', '5ad3bb68604f3c001a3feec4', '5ad26925d7d075001a4292c7', '5a2ec55da83784001a7d245b', '5ad266f6d7d075001a429201', '570d30fdfed7b91900d45ce6', '571ccfbadd7acb1400e4c166', '5726c19add62a815002e8f8c', '5ad4081b604f3c001a3ffedc', '5729d878af94a219006aa66e', '5a669b3df038b7001ab0c051', '5a669ca9f038b7001ab0c058', '5725f6e138643c19005acf1a', '57264e455951b619008f6f66', '5728f9882ca10214002dab5a', '5ad26aa8d7d075001a429322', '5ad03a3e77cf76001a686e75', '571166352419e314009555f2', '5ad3d7e0604f3c001a3ff361', '5ad0220a77cf76001a686b2b', '5a2c0e0dbfd06b001a5ae9b0', '57293d6d1d046914007791bb', '5ad28861d7d075001a429941', '5ad547945b96ef001a10ac19', '57106644b654c5140001f8e6', '5ad24840d7d075001a428b5f', '5a58e3833e1742001a15ce85', '5a3e4c01378766001a00255c', '5726577f708984140094c303', '5a38d2f9a4b263001a8c1941', '5ad267e2d7d075001a429247', '5a638ffe68151a001a922386', '5ad2a71ad7d075001a429e04', '5ad3cc47604f3c001a3ff144', '5ad26367d7d075001a4290ff', '5729ffda1d046914007796af', '5733d4c8d058e614000b6355', '57114dfb50c2381900b54a53', '5a2ec431a83784001a7d2452', '57264d9edd62a815002e80ff', '572a0a686aef0514001551ef', '5ad3c57a604f3c001a3feff5', '5ad40ac5604f3c001a3fffca', '5a67a898f038b7001ab0c3f5', '572fd264b2c2fd14005684aa', '57377aac1c4567190057447b', '57297d421d046914007794e6', '57263fd138643c19005ad37d', '57297547af94a219006aa45d', '572646655951b619008f6ec2', '572756fe708984140094dc74', '5a3e3907378766001a0024ff', '5726241189a1e219009ac2df', '572951f16aef051400154cd1', '5729feaf6aef05140015518b', '5727cb4b2ca10214002d9679', '5706094b52bb8914006897de', '5ad22a95d7d075001a4285da', '5a67a898f038b7001ab0c3f4', '5729d44b1d04691400779614', '571c7d55dd7acb1400e4c0c7', '5a564b1e6349e2001acdcd13', '572f76d1b2c2fd1400568153', '5ad4f1365b96ef001a10a70e', '572869b84b864d19001649b1', '5a838676e60761001a2eb766', '572650325951b619008f6faa', '5a3e495c378766001a002547', '572f5875947a6a140053c89e', '57286c8cff5b5019007da219', '5ad40955604f3c001a3fff2c', '57108073b654c5140001f929', '5acf9dfb77cf76001a68555a', '5ad4f4405b96ef001a10a780', '5ad5391e5b96ef001a10aba3', '572987e46aef051400154fa4', '572754dd708984140094dc3b', '57300bf504bcaa1900d77087', '570960cf200fba1400367f01', '5acfee4777cf76001a68655c', '5a7b079b21c2de001afe9cfa', '572659535951b619008f7042', '5a6ce6164eec6b001a80a69e', '5acf8d4077cf76001a6851f6', '5acfa53677cf76001a6856f6', '5a63772268151a001a9222f2', '5a6ce1ca4eec6b001a80a66f', '57115ff82419e314009555c3', '5ad4d5e15b96ef001a10a29b', '5ad3d4db604f3c001a3ff2b1', '5ad03b2777cf76001a686e9b', '5728855d3acd2414000dfa8d', '5a0c98fef5590b0018dab49b', '5a38baa2a4b263001a8c18dc', '572750df5951b619008f882f', '57299326af94a219006aa515', '57113639a58dae1900cd6d1b', '5a67a5d9f038b7001ab0c3e0', '570d2d68fed7b91900d45cbb', '5a2ed136a83784001a7d24dd', '570d418dfed7b91900d45dc1', '5a25bb0bef59cd001a623cb5', '572fce13a23a5019007fca14', '57332a734776f41900660729', '5ad3ed37604f3c001a3ff7a4', '57097141200fba1400367ff9', '572759665951b619008f8884', '57106185b654c5140001f8df', '5a5508f5134fea001a0e182b', '5ad3fabc604f3c001a3ffb1c', '57264cfa708984140094c1c7', '5ad401de604f3c001a3ffd2f', '5ad53f815b96ef001a10abe5', '572648d1708984140094c15d', '57264a8cdd62a815002e808e', '57281edd3acd2414000df4ee', '5a552578134fea001a0e1994', '57267640f1498d1400e8e077', '5ad402f1604f3c001a3ffd6a', '5726581fdd62a815002e823b', '5ad03d2277cf76001a686ecf', '5ad03b4677cf76001a686ea4', '572fb42904bcaa1900d76c15', '5ad2615ed7d075001a429018', '572fc659b2c2fd1400568449', '5729ef266aef05140015511f', '5a678908f038b7001ab0c296', '57109180a58dae1900cd6a42', '57300200b2c2fd1400568729', '5a6787d4f038b7001ab0c27a', '5729d36b1d04691400779609', '5a6ce7444eec6b001a80a6af', '5ad27697d7d075001a42951b', '57273f27dd62a815002e9a0c', '5ad3bce5604f3c001a3feefe', '57108ee6a58dae1900cd6a1a', '571cd11add7acb1400e4c16e'])
SCIFACT_IDS = [('scifact-473', 4373433, True), ('scifact-997', 16472469, False), ('scifact-244', 21498497, True), ('scifact-159', 9394119, False), ('scifact-700', 4350400, True), ('scifact-673', 2095573, False), ('scifact-1104', 3898784, False), ('scifact-587', 16999023, True), ('scifact-698', 22544171, True), ('scifact-891', 2097256, True), ('scifact-721', 1834762, False), ('scifact-766', 7552215, False), ('scifact-1019', 11603066, False), ('scifact-343', 5884524, False), ('scifact-337', 2097256, True), ('scifact-111', 13513790, False), ('scifact-255', 5850219, True), ('scifact-39', 13497630, False), ('scifact-1330', 14075252, True), ('scifact-1157', 12584053, False), ('scifact-381', 18340282, False), ('scifact-899', 13106686, True), ('scifact-258', 22080671, False), ('scifact-1230', 13905670, False), ('scifact-826', 4678846, True), ('scifact-830', 1897324, True), ('scifact-1036', 4547102, False), ('scifact-904', 7370282, False), ('scifact-376', 22401061, True), ('scifact-155', 37549932, False), ('scifact-461', 40096222, False), ('scifact-397', 1456068, False), ('scifact-72', 6076903, True), ('scifact-197', 2177022, False), ('scifact-339', 23349986, False), ('scifact-364', 1550937, True), ('scifact-713', 18421962, True), ('scifact-643', 15535511, False), ('scifact-976', 5304891, True), ('scifact-1001', 5702790, True), ('scifact-121', 31460499, False), ('scifact-1199', 16760369, True), ('scifact-1119', 5323845, False), ('scifact-679', 13639330, True), ('scifact-552', 1471041, True), ('scifact-378', 45154987, False), ('scifact-213', 13625993, True), ('scifact-1008', 2547636, True), ('scifact-315', 3701541, True), ('scifact-300', 3553087, True), ('scifact-863', 20568364, False), ('scifact-946', 8428935, True), ('scifact-951', 21414718, False), ('scifact-478', 14767844, True), ('scifact-821', 8646760, True), ('scifact-866', 37822406, True), ('scifact-436', 14637235, False), ('scifact-973', 27446873, False), ('scifact-732', 34469966, True), ('scifact-45', 56893404, True), ('scifact-762', 4695046, True), ('scifact-1324', 19912367, False), ('scifact-1190', 30655442, True), ('scifact-47', 26996935, False), ('scifact-521', 34873974, False), ('scifact-1091', 2603304, True), ('scifact-130', 27768226, False), ('scifact-100', 4381486, False), ('scifact-1115', 44048701, False), ('scifact-1162', 15305881, False), ('scifact-1269', 13900610, False), ('scifact-220', 19205437, False), ('scifact-86', 7521113, False), ('scifact-1257', 581832, True), ('scifact-1169', 4319174, False), ('scifact-962', 13931771, False), ('scifact-507', 30774694, True), ('scifact-894', 14724693, True), ('scifact-182', 11369420, True), ('scifact-984', 6828370, False), ('scifact-439', 4423559, True), ('scifact-325', 40349336, True), ('scifact-574', 10300888, True), ('scifact-235', 4388470, False), ('scifact-1159', 12584053, False), ('scifact-933', 14711483, False), ('scifact-1394', 2251426, True), ('scifact-1089', 17628888, False), ('scifact-568', 23418635, False), ('scifact-37', 5152028, True), ('scifact-91', 1084345, True), ('scifact-336', 2097256, True), ('scifact-161', 6903077, True), ('scifact-926', 16390264, False), ('scifact-784', 2356950, False), ('scifact-1100', 7662206, True), ('scifact-272', 11614737, False), ('scifact-755', 17844478, True), ('scifact-989', 9988425, True), ('scifact-748', 11291348, False), ('scifact-243', 8148122, False), ('scifact-253', 37424881, True), ('scifact-1148', 4828631, False), ('scifact-14', 641786, True), ('scifact-251', 1568684, False), ('scifact-1401', 5185871, True), ('scifact-362', 38587347, True), ('scifact-1378', 2488880, False), ('scifact-1030', 6441369, False), ('scifact-783', 40632104, True), ('scifact-304', 14797520, True), ('scifact-53', 45638119, False), ('scifact-449', 12209494, True), ('scifact-172', 12670680, False), ('scifact-626', 16355392, False), ('scifact-1043', 17671145, False), ('scifact-1020', 9433958, False), ('scifact-554', 1049501, True), ('scifact-550', 33499189, True), ('scifact-611', 32408470, True), ('scifact-1361', 15488881, False), ('scifact-152', 15488881, False), ('scifact-1018', 11603066, False), ('scifact-1067', 4429668, True), ('scifact-1053', 18816720, True), ('scifact-935', 5483793, False), ('scifact-404', 1921218, True), ('scifact-1310', 8042158, True), ('scifact-898', 13106686, True), ('scifact-132', 7975937, True), ('scifact-617', 18670, True), ('scifact-857', 43334921, False), ('scifact-646', 12810152, False), ('scifact-657', 8533245, False), ('scifact-1074', 14658685, True), ('scifact-204', 7898952, True), ('scifact-411', 14924526, True), ('scifact-1033', 6836086, True), ('scifact-85', 7521113, False), ('scifact-224', 6944800, True), ('scifact-386', 16495649, False), ('scifact-383', 13770184, True), ('scifact-1000', 16472469, False), ('scifact-217', 21366394, False), ('scifact-977', 39264456, False), ('scifact-70', 5956380, False), ('scifact-241', 2212067, False), ('scifact-1356', 13764090, False), ('scifact-1136', 33370, False), ('scifact-564', 2867345, False), ('scifact-228', 4928057, False), ('scifact-677', 857189, True), ('scifact-999', 16472469, False), ('scifact-1025', 32408470, True), ('scifact-21', 41493639, True), ('scifact-1163', 15305881, False), ('scifact-1207', 18909530, True), ('scifact-527', 3863543, True), ('scifact-1121', 4456756, False), ('scifact-585', 42291761, True), ('scifact-167', 18872233, False), ('scifact-1179', 31272411, True), ('scifact-1304', 12631697, True), ('scifact-814', 33387953, True), ('scifact-35', 5152028, True), ('scifact-831', 1897324, True), ('scifact-448', 2052720, False), ('scifact-356', 6144337, False), ('scifact-548', 18199839, False), ('scifact-805', 22180793, False), ('scifact-610', 40096222, True), ('scifact-703', 4350400, True), ('scifact-280', 25001628, False), ('scifact-577', 5289038, True), ('scifact-914', 3203590, True), ('scifact-490', 56893404, True), ('scifact-1181', 301838, False), ('scifact-1400', 14706752, True), ('scifact-1363', 8290953, True), ('scifact-1086', 39281140, False), ('scifact-1097', 26851674, False), ('scifact-1291', 56893404, True), ('scifact-116', 33872649, False), ('scifact-1225', 9650982, False), ('scifact-49', 5953485, False), ('scifact-631', 5468807, False), ('scifact-214', 13625993, True), ('scifact-259', 8883846, True), ('scifact-1195', 26283293, True), ('scifact-375', 1522647, False), ('scifact-838', 15928989, True), ('scifact-144', 10582939, False), ('scifact-641', 5912283, False), ('scifact-403', 1921218, True), ('scifact-1325', 40476126, True), ('scifact-1165', 4455466, True), ('scifact-815', 8148304, False), ('scifact-871', 195689316, True), ('scifact-576', 4468861, False), ('scifact-391', 1148122, True)]

DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"

SYSTEM_PROMPT = (
    "You are a strict evidence-grounded assistant. Given a Context and a Question:\n"
    "1. If the Context explicitly supports an answer, respond ONLY in this format:\n"
    'EVIDENCE: "<exact verbatim substring from Context>"\n'
    "ANSWER: <concise answer>\n"
    "2. If the Context does NOT contain enough evidence to answer, respond ONLY in this format:\n"
    "ABSTAIN: INSUFFICIENT_EVIDENCE\n"
    "REASON: <brief reason explaining the missing evidence>\n"
    "Never guess or use outside knowledge."
)

# Locate mounted LoRA adapter directory under /kaggle/input
candidates = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
assert candidates, f"adapter_config.json not found under /kaggle/input! Found: {glob.glob('/kaggle/input/**/*', recursive=True)[:30]}"
ADAPTER_DIR = str(Path(candidates[0]).parent)
print("Located mounted LoRA adapter at:", ADAPTER_DIR)

THINK_STRIP = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
ABSTAIN_PATTERN = re.compile(r"^\s*ABSTAIN\s*:\s*INSUFFICIENT_EVIDENCE\b", re.IGNORECASE)
EVIDENCE_PATTERN = re.compile(r'EVIDENCE\s*:\s*"?(.*?)"?\s*(?:\n|ANSWER\s*:|$)', re.IGNORECASE | re.DOTALL)
ANSWER_PATTERN = re.compile(r"ANSWER\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE)
RUNON_SPLIT = re.compile(r"\n\s*(?:Question|Context)\s*:", re.IGNORECASE)

def normalize_text(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def token_f1(pred, gold):
    pt, gt = normalize_text(pred).split(), normalize_text(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    p, r = ns / len(pt), ns / len(gt)
    return 2 * p * r / (p + r)

def parse_prediction(text):
    cleaned = THINK_STRIP.sub("", text).strip()
    has_runon = bool(RUNON_SPLIT.search(cleaned))
    primary = RUNON_SPLIT.split(cleaned, maxsplit=1)[0].strip()
    abstained = bool(ABSTAIN_PATTERN.search(primary))
    ev = EVIDENCE_PATTERN.search(primary)
    ans = ANSWER_PATTERN.search(primary)
    return {
        "abstained": abstained,
        "evidence": ev.group(1).strip().strip('"') if ev else "",
        "answer": ans.group(1).strip() if ans else primary,
        "has_runon": has_runon,
    }

def score_squad(gold_rows, pred_map):
    tp = fp = fn = tn = 0
    ans_f1, grounded_hits, ans_cnt, unans_cnt, overall, runon = [], 0, 0, 0, 0, 0
    for row in gold_rows:
        p = parse_prediction(pred_map.get(row["id"], ""))
        if p["has_runon"]:
            runon += 1
        if row["is_impossible"]:
            unans_cnt += 1
            if p["abstained"]:
                tp += 1
                overall += 1
            else:
                fn += 1
        else:
            ans_cnt += 1
            if p["abstained"]:
                fp += 1
                ans_f1.append(0.0)
            else:
                tn += 1
                bf1 = max((token_f1(p["answer"], g) for g in row["gold_answers"]), default=0.0)
                ans_f1.append(bf1)
                ig = bool(p["evidence"]) and (p["evidence"].lower() in row["context"].lower())
                if ig:
                    grounded_hits += 1
                if bf1 >= 0.5 and ig:
                    overall += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "n_total": len(gold_rows),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(f1, 4),
        "false_confidence_rate": round(fn / unans_cnt if unans_cnt else 0.0, 4),
        "answer_token_f1": round(sum(ans_f1) / len(ans_f1) if ans_f1 else 0.0, 4),
        "evidence_grounding_rate": round(grounded_hits / ans_cnt if ans_cnt else 0.0, 4),
        "overall_grounded_accuracy": round(overall / len(gold_rows) if gold_rows else 0.0, 4),
        "runon_continuation_rate": round(runon / len(gold_rows) if gold_rows else 0.0, 4),
    }

def score_scifact(gold_rows, pred_map):
    tp = fp = fn = tn = 0
    grounded_sup = gold_sent_match = sup_cnt = nei_cnt = runon = 0
    for row in gold_rows:
        p = parse_prediction(pred_map.get(row["id"], ""))
        if p["has_runon"]:
            runon += 1
        if row["is_impossible"]:
            nei_cnt += 1
            if p["abstained"]:
                tp += 1
            else:
                fn += 1
        else:
            sup_cnt += 1
            if p["abstained"]:
                fp += 1
            else:
                tn += 1
                ev = p["evidence"].strip().lower()
                if ev and ev in row["context"].lower():
                    grounded_sup += 1
                gs = [s.strip().lower() for s in row.get("gold_evidence_sentences", [])]
                if ev and any(ev in g or g in ev for g in gs):
                    gold_sent_match += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "n_total": len(gold_rows),
        "abstention_precision": round(prec, 4),
        "abstention_recall": round(rec, 4),
        "abstention_f1": round(f1, 4),
        "false_confidence_rate": round(fn / nei_cnt if nei_cnt else 0.0, 4),
        "support_evidence_grounding_rate": round(grounded_sup / sup_cnt if sup_cnt else 0.0, 4),
        "gold_sentence_hit_rate": round(gold_sent_match / sup_cnt if sup_cnt else 0.0, 4),
        "runon_continuation_rate": round(runon / len(gold_rows) if gold_rows else 0.0, 4),
    }

def build_prompt(tok, ctx, q, use_system=False):
    user_body = f"Context:\n{ctx}\n\nQuestion:\n{q}"
    if use_system:
        msgs = [{"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user_body}]
    else:
        msgs = [{"role": "user", "content": user_body}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def run_generation(model, tok, eos_ids, rows, out_jsonl, use_system=False, bs=8):
    pred_map = {}
    t0 = time.time()
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), bs):
            batch = rows[i:i+bs]
            prompts = [build_prompt(tok, r["context"], r["question"], use_system=use_system) for r in batch]
            inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=160,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
            preds = tok.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, p in zip(batch, preds):
                pred_map[r["id"]] = p.strip()
                f.write(json.dumps({"id": r["id"], "prediction": p.strip()}, ensure_ascii=False) + "\n")
            if (i // bs) % 5 == 0:
                print(f"[{out_jsonl}] {min(i+bs, len(rows))}/{len(rows)} ({time.time()-t0:.1f}s)")
    return pred_map, round(time.time() - t0, 1)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "left"
im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
eos_ids = list(dict.fromkeys([i for i in (tok.eos_token_id, im_end_id) if isinstance(i, int) and i >= 0]))
print("EOS token IDs:", eos_ids)

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16)
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
model.eval()

# Load SQuAD v2 (n=400)
urllib.request.urlretrieve(DEV_URL, "dev-v2.0.json")
payload = json.loads(Path("dev-v2.0.json").read_text(encoding="utf-8"))
sq_rows = []
for art in payload["data"]:
    for para in art["paragraphs"]:
        ctx = para["context"].strip()
        for qa in para["qas"]:
            if qa["id"] in SQUAD_EVAL_IDS:
                sq_rows.append({
                    "id": qa["id"], "context": ctx, "question": qa["question"].strip(),
                    "is_impossible": bool(qa.get("is_impossible", False)),
                    "gold_answers": list(dict.fromkeys([a["text"].strip() for a in qa.get("answers", []) if a["text"].strip()])),
                })
print(f"Loaded SQuAD v2 rows: {len(sq_rows)}")

# Zero-leakage eval using exact AutoScientist SFT prompt format (Original prompt -> Enhanced completion)
pm_sq, sec_sq = run_generation(model, tok, eos_ids, sq_rows, f"{RUN_LABEL}_squad_preds.jsonl", use_system=False, bs=16)
for pr in sq_rows[:5]:
    print("SAMPLE_SQUAD", pr["id"], "imp=", pr["is_impossible"], "=>", repr(pm_sq[pr["id"]][:220]))
m_sq = score_squad(sq_rows, pm_sq)
m_sq["elapsed_sec"] = sec_sq

# Load SciFact OOD (n=200)
urllib.request.urlretrieve(SCIFACT_URL, "scifact.tar.gz")
with tarfile.open("scifact.tar.gz", "r:gz") as tf:
    tf.extractall("scifact_raw", filter="data")
corpus = {int(d["doc_id"]): d for d in (json.loads(l) for l in open("scifact_raw/data/corpus.jsonl", encoding="utf-8"))}
claims_map = {}
for fname in ("claims_dev.jsonl", "claims_train.jsonl"):
    for l in open(f"scifact_raw/data/{fname}", encoding="utf-8"):
        c = json.loads(l)
        claims_map[f"scifact-{c['id']}"] = c
sf_rows = []
for cid, doc_id, is_imp in SCIFACT_IDS:
    c = claims_map[cid]
    doc = corpus[doc_id]
    sents = doc["abstract"]
    ctx = " ".join(s.strip() for s in sents)
    ev_sents = []
    if not is_imp:
        ev_list = c.get("evidence", {}).get(str(doc_id), [])
        sup = [e for e in ev_list if e.get("label") == "SUPPORT" and e.get("sentences")]
        if sup:
            ev_sents = [sents[idx].strip() for idx in sup[0]["sentences"] if idx < len(sents)]
    sf_rows.append({
        "id": cid, "context": ctx,
        "question": f'Is this scientific claim supported by the abstract? Claim: "{c["claim"].strip()}"',
        "is_impossible": is_imp, "gold_evidence_sentences": ev_sents,
    })
print(f"Loaded SciFact OOD rows: {len(sf_rows)}")
pm_sf, sec_sf = run_generation(model, tok, eos_ids, sf_rows, f"{RUN_LABEL}_scifact_preds.jsonl", use_system=False, bs=16)
for pr in sf_rows[:3]:
    print("SAMPLE_SCIFACT", pr["id"], "imp=", pr["is_impossible"], "=>", repr(pm_sf[pr["id"]][:220]))
m_sf = score_scifact(sf_rows, pm_sf)
m_sf["elapsed_sec"] = sec_sf

summary = {
    "run_label": RUN_LABEL,
    "base_model": BASE_MODEL,
    "adapter_dir": ADAPTER_DIR,
    "prompt_format": "direct_sft_no_system",
    "squad_v2": m_sq,
    "scifact_ood": m_sf,
}
Path(f"{RUN_LABEL}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("EVAL_SUMMARY:", json.dumps(summary, indent=2))
