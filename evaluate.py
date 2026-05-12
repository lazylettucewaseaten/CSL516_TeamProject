

from model import *
from util import *


def evaluate(model, origin, graphs, line_graphs, args, device):

    model.eval()
    with torch.no_grad():
        predictions = []
        idx = np.arange(len(origin))

        for i in range(0, len(origin), args.batch_size):
            selected = idx[i:i + args.batch_size]
            if len(selected) == 0:
                continue

            x = [None, None, None]
            gp = [None, None, None]
            fea = [None, None, None]

            batch_graphs = [origin[j] for j in selected]
            x[0], gp[0], fea[0], labels = get_batch_data(
                batch_graphs, device, args.s)

            if args.node_cmp == 1 and graphs is not None:
                batch_cmp = [graphs[j] for j in selected]
                x[1], gp[1], fea[1], _ = get_batch_data(
                    batch_cmp, device, args.s)

            if (args.edge_info == 1 or args.edge_cmp == 1) and line_graphs is not None:
                batch_lg = [line_graphs[j] for j in selected]
                x[2], gp[2], fea[2], _ = get_batch_data(
                    batch_lg, device, args.s)

            prediction, _, _ = model(
                x[0], gp[0], fea[0],
                x[1], gp[1], fea[1],
                x[2], gp[2], fea[2]
            )
            predictions.append(prediction.detach())

    predictions = torch.cat(predictions, 0)
    predictions = predictions.max(1, keepdim=True)[1]
    labels = torch.LongTensor([g.label for g in origin]).to(device)
    correct = predictions.eq(labels.view_as(predictions)).sum().cpu().item()
    acc = correct / float(len(origin))
    return acc
