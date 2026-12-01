
# training
# model = RegionalPointNetVAE(
#     in_features=5,
#     num_regions=34,
#     num_hemispheres=2,
#     latent_dim=32,
#     num_queries=512,
# ).to(device)

model.train() 

epochs = range(500)
losses = []
chamfer = [] 
kl = []

for epoch in range(500): 
    for batch in loader: 
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        region_idx = batch["region_idx"].to(device)
        hemi_idx = batch["hemi_idx"].to(device)

        optimizer.zero_grad()
        recon, mu, logvar, z = model(x, region_idx, hemi_idx, mask=mask)
        loss, rec_loss, kl_loss = vae_loss(recon, x, mu, logvar, beta=1e-3, mask=mask)
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | Chamfer: {rec_loss.item():.4f} | KL: {kl_loss.item():.4f}")
    losses.append(loss.item())
    chamfer.append(rec_loss.item())
    kl.append(kl_loss.item())